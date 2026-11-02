"""Discover original test modules and executable official CLI scripts only."""
import ast
from upstream_inventory import SNAPSHOT
GROUP_TITLES={'tests':{'zh':'官方测试','en':'Official tests'},'examples':{'zh':'官方示例与 CLI','en':'Official examples and CLI'}}
def runnable(path):
 tree=ast.parse(path.read_text())
 return any(isinstance(node,ast.If) and isinstance(node.test,ast.Compare) and any(isinstance(x,ast.Name) and x.id=='__name__' for x in ast.walk(node.test)) and any(isinstance(x,ast.Constant) and x.value=='__main__' for x in ast.walk(node.test)) for node in tree.body)
def discover(catalog,paths):
 rows=[]
 public_cli={
  ('swift/cli/_megatron/' if axis['axis']=='megatron_cli' else 'swift/cli/')+member['name'].replace('-','_')+'.py'
  for axis in catalog['axes'] if axis['axis'] in ('cli','megatron_cli') for member in axis['members']}
 for path in sorted(paths):
  if path in catalog['official_test_files']:group='tests'
  elif (path in public_cli or path.startswith('examples/')) and path.endswith('.py') and (SNAPSHOT/'source'/path).is_file() and runnable(SNAPSHOT/'source'/path):group='examples'
  else:continue
  rows.append(dict(id='official:'+group+':'+path,group=group,category='official_test' if group=='tests' else 'official_script',description_zh=path,description_en=path,sources=[path],discovery_ids=[path]))
 return rows
