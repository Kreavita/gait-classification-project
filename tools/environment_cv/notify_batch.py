"""Run the experiment batch and notify ntfy about terminal outcomes."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

JOB_ERROR = {'failed', 'blocked'}


def read_json(path):
    return json.loads(path.read_text())


def record_pending(path, pending):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(pending) + '\n')
    temporary.replace(path)


def snapshot(root):
    events = {}
    errors = set()
    for path in root.glob('*/*/*/*/*/status.json'):
        arm, fold, task, run, phase, _ = path.relative_to(root).parts
        status = read_json(path)['status']
        if status in JOB_ERROR:
            model = re.sub(r'_seed\d+$', '', run)
            errors.update((f'{arm}/{fold}/{task}/{model}', f'{arm}/{fold.removeprefix("fold_")}/{task}/{model}'))
            title = 'Gait experiment ' + status
        elif phase == 'full' and status == 'completed':
            title = 'Gait experiment completed'
        else:
            continue
        label = f'{run} | {arm} | {fold} | {task} | {phase}'
        events[str(path.relative_to(root))] = (
            f'{path.stat().st_mtime_ns}:{status}', title, label, status in JOB_ERROR)
    for path in [*root.glob('*/fold_*/*/speed.json'), root / 'pilot_speed.json']:
        if path.is_file():
            label = str(path.relative_to(root))
            events[label] = (str(path.stat().st_mtime_ns), 'Gait speed evaluation completed', label, False)
    failures = root / 'failures.json'
    if failures.is_file():
        for job, data in read_json(failures).items():
            if job not in errors:
                events['failure:' + job] = (json.dumps(data, sort_keys=True),
                                           'Gait experiment error', job + ' | see batch.log', True)
    return events


def send(url, notification):
    title, label, is_error = notification
    request = Request(url, data=label.encode('utf-8'), method='POST',
                      headers={'Title': title, 'Priority': 'high' if is_error else 'default'})
    with urlopen(request, timeout=5):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_root', type=Path, help='Batch output directory')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error('Pass the command to monitor after the output root')
    root = args.output_root
    topic_file = root / '.ntfy-url'
    url = os.environ.get('NTFY_URL') or (topic_file.read_text().strip() if topic_file.is_file() else '')
    endpoint = urlsplit(url)
    if endpoint.scheme != 'https' or endpoint.netloc != 'ntfy.sh' or not re.fullmatch(r'/[\w-]+', endpoint.path):
        raise ValueError('Expected an HTTPS ntfy.sh topic')
    pending_path = root / '.ntfy-pending.json'
    pending = read_json(pending_path) if pending_path.exists() else {}
    seen = {key: event[0] for key, event in snapshot(root).items()}
    child = subprocess.Popen(args.command)
    sent_error = False

    def stop(signum, _frame):
        if child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def scan():
        nonlocal sent_error
        current = snapshot(root)
        new = {}
        for key, (version, *event) in current.items():
            if seen.get(key) != version:
                new[key + ':' + version] = event
                sent_error |= event[-1]
        seen.clear()
        seen.update({key: event[0] for key, event in current.items()})
        if new:
            pending.update(new)
            record_pending(pending_path, pending)

    def flush():
        for key, event in list(pending.items()):
            try:
                send(url, event)
            except (URLError, TimeoutError, OSError) as error:
                print(f'ntfy delivery failed ({type(error).__name__}); queued for retry.', file=sys.stderr, flush=True)
                break
            del pending[key]
            record_pending(pending_path, pending)

    while True:
        scan()
        flush()
        try:
            code = child.wait(timeout=10)
            break
        except subprocess.TimeoutExpired:
            continue
    scan()
    if code and not sent_error:
        pending[f'batch:{time.time_ns()}'] = [
            'Gait batch error', f'Exit code {code} | see batch.log on Coder', True]
        record_pending(pending_path, pending)
    for attempt in range(3):
        if not pending:
            break
        if attempt:
            time.sleep(5)
        flush()
    return code if code >= 0 else 128 - code


if __name__ == '__main__':
    raise SystemExit(main())
