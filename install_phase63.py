import ast
from pathlib import Path
from datetime import datetime

path = Path('backend/main.py')
assert path.is_file() and Path('backend/security.py').is_file(), 'Run from project root after extracting ZIP.'
source = path.read_text()
if 'app.add_middleware(ApiProtectionMiddleware' in source:
    print('API protection registration already present. Check it is before CORS.')
    raise SystemExit(0)
tree = ast.parse(source)
locations = []
for node in tree.body:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        continue
    call = node.value
    func = call.func
    if not (isinstance(func, ast.Attribute) and func.attr == 'add_middleware' and isinstance(func.value, ast.Name) and func.value.id == 'app'):
        continue
    if call.args and (getattr(call.args[0], 'id', None) == 'CORSMiddleware' or getattr(call.args[0], 'attr', None) == 'CORSMiddleware'):
        locations.append(node.lineno - 1)
if len(locations) != 1:
    raise SystemExit('Could not identify exactly one top-level CORS registration. No changes made.')
lines = source.splitlines(keepends=True)
lines[locations[0]:locations[0]] = ['from backend.security import ApiProtectionMiddleware\n', 'app.add_middleware(ApiProtectionMiddleware)\n\n']
updated = ''.join(lines)
compile(updated, str(path), 'exec')
backup = Path.home() / 'Downloads' / ('backend_main_before_phase63_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.py')
backup.parent.mkdir(parents=True, exist_ok=True)
backup.write_text(source)
path.write_text(updated)
print('API protection installed before CORS registration.')
print('Backup:', backup)
