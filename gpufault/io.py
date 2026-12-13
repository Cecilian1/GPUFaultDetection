"""Small shared I/O primitives; importing this module has no scientific side effects."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def code_files():
    return tuple(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'gpufault').rglob('*.py'))) + ('main.py',)


def snapshot_source():
    """Content-addressed source/config snapshot for every new experiment identity."""
    import zipfile
    names = (*code_files(), 'pyproject.toml', 'uv.lock', 'config/experiments.json',
             'config/input_split.json', 'config/data_exclusions.json')
    files = {name: sha256(ROOT/name) for name in names}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    destination = ROOT/'results/source_archives'/f'{digest}.zip'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        import uuid
        temporary = destination.parent/(uuid.uuid4().hex[:16]+'.tmp')
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(2026, 12, 6, 0, 0, 0))
                archive.writestr(info, (ROOT/name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
            archive.writestr('SOURCE_MANIFEST.json', json.dumps(files, sort_keys=True))
        temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        if json.loads(archive.read('SOURCE_MANIFEST.json')) != files:
            raise ValueError('Source snapshot manifest mismatch')
        for name, expected in files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f'Source snapshot damaged: {name}')
    return {'path': destination.relative_to(ROOT).as_posix(), 'sha256': sha256(destination),
            'content_signature': digest}


def source_module_path(name):
    mapping = read_json(ROOT/'reproducibility/migration.json')['relocated']
    return ROOT/mapping['scripts/'+name]


def save_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def synchronize(device):
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)


def experiment_lock(folder):
    """Crash-released process lock shared by semantic and graph lifecycles."""
    from contextlib import contextmanager
    import os
    @contextmanager
    def locked():
        folder_path = Path(folder)
        folder_path.mkdir(parents=True, exist_ok=True)
        with (folder_path/'run.lock').open('a+b') as stream:
            if os.name == 'nt':
                import msvcrt
                if stream.seek(0, 2) == 0:
                    stream.write(b'0'); stream.flush()
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise ValueError('Another process holds this run') from error
            else:
                import fcntl
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    raise ValueError('Another process holds this run') from error
            try:
                yield
            finally:
                if os.name == 'nt':
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return locked()
