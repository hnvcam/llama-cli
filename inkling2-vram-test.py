#!/usr/bin/env python3
"""One long-context request to an already running Strata Inkling server.

Usage: ./inkling2-vram-test.py [--context 64k] [--server http://127.0.0.1:1234]
Defaults reproduce the 65,280-input / 128-output test. Never starts, stops or
reconfigures a server. Token-count requests do not run inference. Results go in
./vram-test-results/<timestamp>/ beside this script. Exit: 0 pass, 1 fail,
2 setup error or inconclusive. Uses the installed Strata tokenizer/Python.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request


def size(value):
    try:
        n = int(value[:-1]) * 1024 if value.lower().endswith('k') else int(value)
        if n > 0:
            return n
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('use a positive token count, for example 65536 or 64k')


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--strata-root', type=Path, default=Path(__file__).resolve().parent.parent / 'Strata')
    p.add_argument('--config', type=Path, help='default: <strata-root>/strata-inkling2-sq10.json')
    p.add_argument('--server', help='server origin; default: config host and port')
    p.add_argument('--context', type=size, default=65536, help='test context budget (default: 64k)')
    p.add_argument('--prompt-tokens', type=size, help='exact input tokens; default: context minus 256')
    p.add_argument('--output-tokens', type=size, default=128, help='maximum generated tokens (default: 128)')
    p.add_argument('--gpu', help='GPU index or UUID to summarize; default: config GPU UUID/index')
    p.add_argument('--wait', type=float, default=300, help='seconds to wait for an idle slot (default: 300)')
    p.add_argument('--timeout', type=float, default=900, help='inference timeout in seconds (default: 900)')
    p.add_argument('--out', type=Path, help='new directory for request, response, GPU samples and report')
    p.add_argument('--api-key-env', default='STRATA_API_KEY', help='environment variable containing server key')
    p.add_argument('--prepare-only', action='store_true', help='size and save the prompt without running inference')
    return p


def classify(result):
    log = result.get('engine_log_during_test', '')
    match = re.search(r'ended at (\d+) tokens: VRAM exhausted.*?to (\d+) tokens', log)
    if match:
        return 'FAIL', f'VRAM exhausted at {int(match[1]):,} tokens while growing KV to {int(match[2]):,} tokens'
    if re.search(r'VRAM exhausted|out of memory|CUDA error|CUDA_ERROR|slot \d+ ended at', log, re.I):
        return 'FAIL', 'Engine log contains an allocation or execution failure; see engine-log-during-test.txt'
    response = result.get('response', {})
    if result.get('error') or response.get('error'):
        return 'FAIL', str(result.get('error') or response['error'])
    usage = response.get('usage', {})
    if int(usage.get('output_tokens', 0)) <= 0:
        return 'INCONCLUSIVE', 'No output tokens generated; API prompt counts alone do not prove successful ingestion'
    total_input = sum(int(usage.get(k, 0)) for k in ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
    if total_input != result['prompt_tokens_counted']:
        return 'INCONCLUSIVE', f'API reports {total_input} input tokens; expected {result["prompt_tokens_counted"]}'
    if result.get('log_read_error'):
        return 'INCONCLUSIVE', 'Could not inspect the engine log for allocation failures'
    return 'PASS', f'Completed the long prompt and generated {usage["output_tokens"]} tokens without a logged allocation failure'


def main():
    args = parser().parse_args()
    root = args.strata_root.expanduser().resolve()
    config_path = (args.config or root / 'strata-inkling2-sq10.json').expanduser().resolve()
    if not config_path.is_file() and args.config is None:
        config_path = root / 'terminal/strata-inkling2-sq10.json'
    cfg_bytes = config_path.read_bytes()
    cfg = json.loads(cfg_bytes)
    runtime = Path(cfg['exe']).parent
    # The bundled interpreter carries regex, which the Strata tokenizer needs.
    try:
        import regex  # noqa: F401
    except ImportError:
        python = runtime / 'control/python/bin/python3'
        if not python.is_file() or Path(sys.executable).resolve() == python.resolve():
            raise RuntimeError('Strata Python with the regex module is required')
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    base = (args.server or f'http://{cfg.get("host", "127.0.0.1")}:{cfg.get("port", 1234)}').rstrip('/')
    if base.endswith('/v1'):
        base = base[:-3]
    headers = {'Content-Type': 'application/json'}
    key = os.environ.get(args.api_key_env)
    if key:
        headers['Authorization'] = 'Bearer ' + key

    def request(path, body=None, timeout=30):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)

    health = request('/health')
    if health.get('family') != 'inkling2' or not health.get('loaded'):
        raise RuntimeError(f'Expected a loaded Inkling 2 server: {health}')
    target = args.prompt_tokens if args.prompt_tokens is not None else args.context - 256
    if target <= 0 or target + args.output_tokens > args.context:
        raise ValueError('Input tokens plus output tokens must fit the requested context')
    if args.context > int(health['max_context']):
        raise ValueError(f'Server context is only {health["max_context"]} tokens')
    if args.wait < 0 or args.timeout <= 0:
        raise ValueError('--wait must be nonnegative and --timeout positive')
    out = (args.out or Path(__file__).resolve().parent / 'vram-test-results' / datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2) + '\n')

    paths = [runtime / 'control/tools', root / 'terminal/tools']
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    from strata_tokenizer import Tokenizer
    td = Path(cfg['tokenizer'])
    vocab = json.loads((td / 'vocab.json').read_text())
    tokens = [''] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    tcfg = json.loads((td / 'tokenizer.json').read_text())
    tok = Tokenizer(tokens, (td / 'merges.txt').read_text().splitlines(), json.loads((td / 'token_type.json').read_text()), tcfg['pre'], tcfg['special_ids'])
    sources = ['docs/DETAILS.md', 'docs/TERMINAL_LAUNCH.md', 'docs/HOW_IT_WORKS.md', 'docs/MODELS.md', 'docs/MULTI_GPU.md']
    corpus = '\n\n'.join('FILE: ' + p + '\n' + (root / p).read_text() for p in sources)
    corpus_ids = tok.encode(corpus)
    needed = max(1, target - 150)
    body_ids = (corpus_ids * ((needed + len(corpus_ids) - 1) // len(corpus_ids)))[:needed]
    head = 'This is a single VRAM capacity test. Read this reference material:\n\n'
    tail = '\n\nWrite a detailed numbered guide to model setup, memory, serving, troubleshooting and performance. Continue for at least 30 points.'
    payload = {'model': health['model'], 'max_tokens': args.output_tokens, 'output_config': {'effort': 'low'}, 'messages': [{'role': 'user', 'content': ''}], 'stream': False}
    counts = []
    for attempt in range(12):
        payload['messages'][0]['content'] = head + tok.decode(body_ids) + tail
        count = request('/v1/messages/count_tokens', payload, timeout=120)['input_tokens']
        counts.append(count)
        print(f'Prompt sizing: {count:,} / {target:,} tokens', flush=True)
        if count == target:
            break
        delta = target - count
        if delta > 0:
            body_ids.extend((corpus_ids * ((delta + len(corpus_ids) - 1) // len(corpus_ids)))[:delta])
        else:
            body_ids = body_ids[:max(0, len(body_ids) + delta)]
    if count != target:
        raise RuntimeError(f'Could not size prompt exactly; no inference sent. Counts: {counts}')
    save('request.json', payload)
    if args.prepare_only:
        print(f'Prepared prompt only; no inference sent. Files: {out}')
        return 0
    deadline = time.monotonic() + args.wait
    last_notice = -30
    while True:
        slots = request('/slots')
        if not slots or any('is_processing' not in s for s in slots):
            raise RuntimeError('Cannot determine whether the server is idle; no inference sent')
        if not any(s['is_processing'] for s in slots):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Server stayed busy; no inference sent')
        if time.monotonic() - last_notice >= 30:
            print('Waiting for the server to become idle...', flush=True)
            last_notice = time.monotonic()
        time.sleep(min(3, max(0, deadline - time.monotonic())))
    log = Path(cfg['log'])
    offset = log.stat().st_size
    log_inode = log.stat().st_ino
    gpu_selector = args.gpu or cfg.get('env', {}).get('CUDA_VISIBLE_DEVICES') or cfg.get('gpu', '1')
    gpu_selector = str(gpu_selector).split(',')[0]

    def gpu():
        fields = ['index', 'uuid', 'name', 'memory.total', 'memory.used', 'memory.free', 'utilization.gpu', 'temperature.gpu']
        proc = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10)
        return {'time': datetime.datetime.now().astimezone().isoformat(), 'gpus': [dict(zip(fields, [c.strip() for c in row])) for row in csv.reader(io.StringIO(proc.stdout))]}

    before_gpu = gpu()  # Verify monitoring before sending any inference.
    if not any(g['uuid'] == gpu_selector or g['index'] == gpu_selector for g in before_gpu['gpus']):
        raise ValueError(f'GPU {gpu_selector} not found')
    save('before.json', {'health': health, 'slots': slots, 'gpu': before_gpu, 'server': base, 'config': str(config_path), 'config_sha256': hashlib.sha256(cfg_bytes).hexdigest(), 'counts': counts, 'sources': sources})
    done = threading.Event()
    samples = [before_gpu]
    result = {'inference_requests': 1, 'prompt_tokens_counted': count, 'max_output_tokens': args.output_tokens, 'gpu_selector': gpu_selector}
    start = time.monotonic()

    def monitor():
        last = -30
        with (out / 'gpu.jsonl').open('w') as stream:
            while not done.is_set():
                try:
                    sample = gpu()
                    sample['elapsed_s'] = round(time.monotonic() - start, 3)
                    samples.append(sample)
                    stream.write(json.dumps(sample) + '\n')
                    stream.flush()
                    if sample['elapsed_s'] - last >= 30:
                        selected = next(g for g in sample['gpus'] if g['uuid'] == gpu_selector or g['index'] == gpu_selector)
                        print(f'{sample["elapsed_s"]:.0f}s: {selected["name"]}: {selected["memory.used"]} MiB used, {selected["memory.free"]} MiB free', flush=True)
                        last = sample['elapsed_s']
                except Exception as exc:
                    result.setdefault('monitor_errors', []).append(str(exc))
                done.wait(1)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    print(f'Sending ONE inference request: {count:,} input, up to {args.output_tokens} output. Results: {out}', flush=True)
    try:
        result['response'] = request('/v1/messages', payload, timeout=args.timeout)
        save('response.json', result['response'])
    except Exception as exc:
        result['error'] = repr(exc)
        if hasattr(exc, 'read'):
            result['error_body'] = exc.read().decode(errors='replace')
    finally:
        result['elapsed_s'] = time.monotonic() - start
        done.set()
        worker.join(timeout=15)
        for name, path in [('health_after', '/health'), ('slots_after', '/slots'), ('server_status_after', '/v1/status')]:
            try:
                result[name] = request(path, timeout=10)
            except Exception as exc:
                result[name] = {'error': str(exc)}
        try:
            if log.stat().st_ino != log_inode or log.stat().st_size < offset:
                raise RuntimeError('Engine log rotated during the test')
            with log.open('rb') as stream:
                stream.seek(offset)
                result['engine_log_during_test'] = stream.read().decode(errors='replace')
        except Exception as exc:
            result['log_read_error'] = str(exc)
        (out / 'engine-log-during-test.txt').write_text(result.get('engine_log_during_test', ''))
        selected = [g for sample in samples for g in sample['gpus'] if g['uuid'] == gpu_selector or g['index'] == gpu_selector]
        result['peak_used_mib'] = max(int(g['memory.used']) for g in selected)
        result['minimum_free_mib'] = min(int(g['memory.free']) for g in selected)
        try:
            result['config_unchanged'] = config_path.read_bytes() == cfg_bytes
        except OSError:
            result['config_unchanged'] = False
        result['verdict'], result['reason'] = classify(result)
        save('result.json', result)
        report = (f'{result["verdict"]}: {result["reason"]}\n'
                  f'Input: {count:,} tokens; output limit: {args.output_tokens}; elapsed: {result["elapsed_s"]:.2f}s\n'
                  f'GPU peak used: {result["peak_used_mib"]:,} MiB; minimum free: {result["minimum_free_mib"]:,} MiB\n'
                  f'Config unchanged: {result["config_unchanged"]}. No server starts, stops or restarts performed.\n'
                  'One inference request; no warmup or retry. Engine errors take precedence over API usage counts.\n')
        (out / 'report.txt').write_text(report)
        print(report, end='', flush=True)
    return {'PASS': 0, 'FAIL': 1, 'INCONCLUSIVE': 2}[result['verdict']]


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(2)
