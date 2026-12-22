from perf36 import *
torch.set_num_threads(3)
g=P('../night35/received/F');c=codec(g/'data');req=rows(g/'novel34.jsonl')[:16]
for name in ['transformer','pre9','pre17']:
 m=model(name)
 k={'transformer':'transformer','pre9':'base','pre17':'late'}[name]
 m.load_state_dict(torch.load(g/'seed-2711'/(k+'.pt'),weights_only=True,map_location='cpu'));m.eval()
 a,b=[serve(m,c,req,4,v)['answers'] for v in [True,False]]
 print(name,sum(x['tokens']==y['tokens'] for x,y in zip(a,b)))
