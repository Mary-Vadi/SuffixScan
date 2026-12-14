"""Prepare and verify the archived experiment code without running experiments."""
from pathlib import Path
import ast
import hashlib
import json
import re
  
ROOT = Path(__file__).resolve().parent
   
def repair_text(s):
    try:
        return s.encode('latin1').decode('utf8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        def fix(m):
            try:
                return m.group().encode('latin1').decode('utf8')
            except UnicodeDecodeError:
                return m.group()
        return re.sub(r'[\x80-\xff]+', fix, s)

records=[]
modules={}
for path in sorted((ROOT/'notebooks').rglob('*.ipynb')):
    notebook=json.loads(path.read_text(encoding='utf8'))
    for cell in notebook['cells']:
        cell['source']=[repair_text(line) for line in cell['source']]
        if cell['cell_type']=='code':
            cell['outputs']=[]
            cell['execution_count']=None
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    tag=path.stem
    for cell in notebook['cells']:
        source=''.join(cell['source'])
        if not source.startswith('%%writefile '):
            continue
        first,body=source.split('\n',1)
        name=Path(first.split()[-1]).name
        ast.parse(body,filename=name)
        target=ROOT/'archive'/tag/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(body.encode('utf8'))
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        records.append({'notebook':str(path.relative_to(ROOT)).replace('\\','/'),
                        'module':str(target.relative_to(ROOT)).replace('\\','/'),'sha256':digest})
        if tag=='component_analysis':
            modules[name]=body.encode('utf8')

expected={
 'adaplus_step7.py':'6181c3d582ae619fc8c55aeb01723a95b43444c2b19645408ff21bd92aa74cd3',
 'adaplus_step8.py':'3f756af1c9c99faf8cd08e0357befcbe1ab56fc38c495355feb79d96a73bcb27',
 'adaplus_post.py':'d0b0d7bf385bd0ed28780e45208163882ba50cd6e471027a023e881f9d374cdc',
}
for name,digest in expected.items():
    actual=hashlib.sha256(modules[name]).hexdigest()
    assert actual==digest,(name,actual)
shared=hashlib.sha256(b''.join(modules[n] for n in ['adaplus_core.py','adaplus_extract.py','adaplus_eval.py','adaplus_io.py'])).hexdigest()
assert shared=='0d792943491ff710614916540029090c2d680b9f9ed6ace115786c208bbbb967',shared
for name,body in modules.items():
    target=ROOT/'src'/name
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(body)
report={'checks':{'notebooks_parse':True,'extracted_modules_parse':True,'main_code_hashes_match':True},
        'shared_library_sha256':shared,'modules':records,
        'not_executed':['language-model generation','GPU scoring','full experiment reruns']}
(ROOT/'CODE_PROVENANCE.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps({'notebooks':len(list((ROOT/'notebooks').rglob('*.ipynb'))),'archived_modules':len(records),'main_modules':len(modules),'hashes_verified':True}))
