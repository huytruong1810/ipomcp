"""drive.py BIN KIND PROBLEMS ROOT DOMAIN H [ID ...]   runs the first program under the limits of the rules, section 6, one problem at a time.
KIND pilot: starts at H and goes down by one as soon as a problem is stopped by a limit; then all twelve run again. KIND final or made: H stays; a stop by memory is repeated once, in a later start with ALONE=1 in the environment, when no other run of ours is on the machine.
Every attempt has a folder of its own: ROOT/KIND-INPUT/DOMAIN-H/tries/NUMBER/. A finished block goes to ROOT/KIND-INPUT/DOMAIN-H/ once; a repeated one must be the same, byte for byte.
A second start goes on where the first one ended. An attempt that something else interrupted ends this program; the next start tries it again, and it does not count as stopped. Prints counts only."""
import fcntl, hashlib, json, os, subprocess, sys
from blocks import BLOCKS, block, parse, problems

LIMIT = 3_000_000_000


def attempts(folder):
    path = os.path.join(folder, 'attempts.jsonl')
    return [parse(t) for t in open(path)] if os.path.exists(path) else []


def take(folder, tried, name, horizon):
    """Moves the finished blocks of one attempt to their place."""
    for b in BLOCKS:
        if block(tried, name, horizon, b) is None: continue
        ends = [f'{name}.{b}.{e}' for e in ('added', 'flags', 'jsonl')]          # the block itself comes last
        if os.path.exists(os.path.join(folder, ends[-1])):
            for e in ends:
                if open(os.path.join(folder, e), 'rb').read() != open(os.path.join(tried, e), 'rb').read(): sys.exit(f'{e}: a repeated block differs; everything stops')
        else:
            for e in ends: os.link(os.path.join(tried, e), os.path.join(folder, e + '.new')); os.replace(os.path.join(folder, e + '.new'), os.path.join(folder, e))


def one(binary, kind, path, folder, name, horizon, prefix):
    """One attempt. True if both blocks ended, else the limit that stopped it."""
    number = 1 + max([0, *(int(x) for x in os.listdir(os.path.join(folder, 'tries')))]) if os.path.isdir(os.path.join(folder, 'tries')) else 1
    tried = os.path.join(folder, 'tries', f'{number:04d}'); os.makedirs(tried)
    said = subprocess.run([*prefix, binary, 'run', kind, path, name, str(horizon), tried, f'{number:04d}', str(1 + len({x['run'] for x in attempts(folder) if x['problem'] == name}))], stdout=subprocess.DEVNULL)
    lines = attempts(tried)
    if len(lines) != 2: sys.exit(f'{name}: the attempt left no record (exit {said.returncode}); everything stops')
    take(folder, tried, name, horizon)
    with open(os.path.join(folder, 'attempts.jsonl'), 'a') as f: f.writelines(json.dumps(x) + '\n' for x in lines); f.flush(); os.fsync(f.fileno())
    if all(x['ended'] for x in lines): return True
    limits = [x['limit'] for x in lines if not x['ended'] and x['limit']]
    if not limits: sys.exit(f'{name}: ended by itself ({lines[0]["reason"] or lines[1]["reason"]}); a fault of the program or of the machine, everything stops')
    return limits[0]


def main(binary, kind, path, root, domain, horizon, *only, prefix=('systemd-run', '--user', '--scope', '-q', '-p', f'MemoryMax={LIMIT}', '-p', 'MemorySwapMax=0', 'taskset', '-c', '2-23', 'nice', '-n', '15')):
    binary, path = os.path.abspath(binary), os.path.abspath(path); digest = hashlib.sha256(open(path, 'rb').read()).hexdigest(); horizon = int(horizon); os.umask(0o077)
    ids = [x['id'] for x in problems(path) if x['domain'] == domain and (not only or x['id'] in only)]
    if kind == 'pilot' and (only or len(ids) != 12): sys.exit('the trial has twelve problems')
    top = os.path.join(os.path.abspath(root), f'{kind}-{digest[:16]}'); os.makedirs(top, exist_ok=True)
    held = open(os.path.join(top, f'{domain}.lock'), 'w'); fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while horizon:
        folder = os.path.join(top, f'{domain}-{horizon}'); os.makedirs(folder, exist_ok=True); stopped = later = 0
        for name in ids:
            old = [x for x in attempts(folder) if x['problem'] == name]; last = [x for x in old if old and x['run'] == old[-1]['run']]; stops = {x['run']: x['limit'] for x in old if not x['ended'] and x['limit']}
            if last and all(x['ended'] for x in last): continue
            result = list(stops.values())[-1] if stops else one(binary, kind, path, folder, name, horizon, prefix)
            if result == 'memory' and kind != 'pilot' and len(stops) < 2:
                if stops and os.environ.get('ALONE') == '1': result = one(binary, kind, path, folder, name, horizon, prefix)
                else: later += 1; continue
            if result is not True:
                stopped += 1
                if kind == 'pilot': break
        done = {b: sum(os.path.exists(os.path.join(folder, f'{i}.{b}.jsonl')) for i in ids) for b in BLOCKS}
        print(f'{domain} H {horizon}: {len(ids)} problems, base blocks {done["base"]}, variations {done["variation"]}, stopped by a limit {stopped}' + (f', to be repeated alone {later}' if later else ''), flush=True)
        if later: return 2
        if kind != 'pilot' or not stopped: break
        horizon -= 1
    if not horizon: print(f'{domain}: no horizon is left'); return 1
    if kind == 'final' and len(ids) - done['base'] > 4: print(f'{domain}: more than four base blocks are missing; the horizon goes down by one, after a new paired trial (rules, section 6)'); return 1
    return 0


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
