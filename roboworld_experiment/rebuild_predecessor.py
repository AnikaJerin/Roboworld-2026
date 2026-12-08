import json
from pathlib import Path
root=Path(__file__).resolve().parent
notebook=Path('/Users/anika/Downloads/SpatialForge_Measured_Fast_Routes.ipynb')
nb=json.loads(notebook.read_text());scope={}
for i in (3,4,5):exec(''.join(nb['cells'][i]['source']),scope)
data={name:scope['records_from_metadata'](root/'metadata'/(name+'.pt'),name) for name in scope['EXPECTED']}
for name,rows in data.items():
 print('Loaded',name,len(rows),'expected',scope['EXPECTED'][name],flush=True)
 assert len(rows)==scope['EXPECTED'][name]
bundle=scope['fit_fast_bundle'](data,root/'predecessor',scope['MEASUREMENT'])
results=scope['verify_fast_confirmation'](bundle,data,scope['metrics'],root/'predecessor',scope['MEASUREMENT'])
print('Validation comparison:',json.dumps(results),flush=True)
