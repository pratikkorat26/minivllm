"""Compare the existing KV gather with an experimental block-wise gather."""

import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'benchmarks/execution_timing'))
if os.environ.get('KV_INTERMEDIATE_BUCKET') == '1':
 import inspect
 import textwrap
 import inference.executor as executor_module
 source = textwrap.dedent(inspect.getsource(executor_module.PagedModelExecutor._forward))
 original = 'max_seq_len = _next_power_of_two(max_seq_len)'
 candidate = ('max_seq_len = ((max_seq_len + 4095) // 4096) * 4096 '
              'if max_seq_len > 32768 else _next_power_of_two(max_seq_len)')
 assert source.count(original) == 1
 namespace = {}
 exec(compile(source.replace(original, candidate), '<intermediate-kv-bucket>', 'exec'),
      executor_module.__dict__, namespace)
 executor_module.PagedModelExecutor._forward = namespace['_forward']
if os.environ.get('KV_BLOCK_GATHER')=='1':
 from lfm3.attention import GroupedQueryAttention
 original=GroupedQueryAttention._gather_batch_kv
 def gather(self, *, block_tables, max_seq_len, paged_kv_cache, key_positions=None):
  if key_positions is not None:
   return original(self,block_tables=block_tables,max_seq_len=max_seq_len,paged_kv_cache=paged_kv_cache,key_positions=key_positions)
  size=paged_kv_cache.block_size
  ids=block_tables[:,:((max_seq_len+size-1)//size)].clamp_min(0)
  def read(x):
   y=x[ids].permute(0,2,1,3,4)
   return y.reshape(block_tables.shape[0],x.shape[1],-1,x.shape[-1])[:,:,:max_seq_len,:]
  return read(paged_kv_cache.k_blocks),read(paged_kv_cache.v_blocks)
 GroupedQueryAttention._gather_batch_kv=gather
prompt=json.loads((ROOT / 'benchmarks/software_phases_long_budget2048.json').read_text())['config']['prompt']
context = int(os.environ.get('KV_PROMPT_TOKENS', '8118'))
if context in (16384, 32704, 32768):
 from lfm3.tokenizer import apply_chat_template
 from runtime.provider import Lfm3Tokenizer
 if context == 16384:
  prompt = (prompt + '\n') * 2 + ' test' * 159
 else:
  prompt = (prompt + '\n') * 4 + ' test' * (context - 32439)
 tokenizer = Lfm3Tokenizer(str(ROOT / 'LFM3-1.7B/tokenizer.json'))
 assert len(tokenizer.encode(apply_chat_template(prompt))) == context
elif context != 8118:
 raise ValueError('KV_PROMPT_TOKENS must be 8118, 16384, 32704 or 32768')
sys.argv=['handoff.py','--batch-size','1','--output-tokens','64','--variant','full','--decode-steps','8','--stream','--require-platform-profile','performance','--repeats','3','--prompt',prompt,'--output',os.environ['OUT']]
if context != 8118:
 # The prompt plus generation needs more than the harness's 16K default.
 # Compile using the original filename so its repository-root lookup works.
 path = ROOT / 'benchmarks/execution_timing/handoff.py'
 budget = 33024 if context >= 32704 else 32768
 source = path.read_text().replace('                16384, args.batch_size * (args.output_tokens + 128)', f'                {budget}, args.batch_size * (args.output_tokens + 128)')
 assert source != path.read_text()
 exec(compile(source, str(path), 'exec'), {'__name__': '__main__', '__file__': str(path)})
else:
 runpy.run_path(str(ROOT / 'benchmarks/execution_timing/handoff.py'),run_name='__main__')
