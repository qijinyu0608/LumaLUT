import json, shutil, subprocess, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta
from report import analyse, root, select, primary, seeds, completed

stop=1798298820
train_end=stop-24*60
def status(*args):
    print(datetime.now(timezone(timedelta(hours=8))).strftime('%F %T'), *args,flush=True)

def run(args,log,deadline):
    if time.time()>=deadline: return False
    status(*args)
    log.parent.mkdir(exist_ok=True,parents=True)
    with log.open('a') as f:
        try:
            p=subprocess.run(['timeout','-k','8',str(max(1,int(deadline-time.time()))),*map(str,args)],stdout=f,stderr=subprocess.STDOUT)
        except OSError:
            traceback.print_exc()
            return False
    if p.returncode:
        status('Interrupted or failed',p.returncode,log,log.read_text()[-350:])
    return p.returncode==0

def update():
    try: analyse()
    except Exception: traceback.print_exc()

def bench(group,seed,arch,opts,limit):
    path=root/'4k'/group/str(seed)/arch
    if (path/'report.json').exists():return
    extra=['--resume'] if (path/'partial.json').exists() else []
    cmd=[sys.executable,'-u','-m','lumalut','benchmark','data/prepared/uhdll-4k.json','--device','cuda',
         '--output',path,'--lpips','--warmup',1,'--repeats',3,*opts,*extra]
    if run(cmd,path.with_suffix('.log'),limit): update()

def evaluate(name,seed,limit):
    p=root/name/str(seed)
    bench(name,seed,'spatial',['--global-model',p/'global.pt','--spatial-model',p/'spatial.pt',
          '--methods','learned_global','global_refined','learned_spatial','learned_refined'],limit)
    bench(name,seed,'guided',['--spatial-model',p/'guided.pt','--methods','learned_spatial','learned_refined',
          'flat_guide','learned_no_spatial','learned_downsample'],limit)

def publish(winner):
    source=root/winner['group']/'42'
    target=root/'selected'
    target.mkdir(exist_ok=True)
    for f in ['guided.pt','guided.json','guided.history.json','spatial.pt','global.pt']:
        if (source/f).exists():
            tmp=target/(f+'.tmp')
            shutil.copy2(source/f,tmp)
            tmp.replace(target/f)
    (target/'selection.json').write_text(json.dumps(winner,indent=2))

def plan():
    for s,h in [(17,24),(33,128),(25,24),(25,128),(17,64),(33,64)]:
        yield s,h,160,18,.006
    for e,lr in [(48,.003),(72,.002),(48,.006),(96,.003)]:
        for res in (160,320,480):
            for s,h in [(25,64),(33,128),(17,24),(25,128)]:
                yield s,h,res,e,lr

def main():
    while (Path('/proc/1906').exists() or Path('/proc/613').exists()) and time.time()<train_end:
        time.sleep(5)
    if not (root/primary/'done').exists():
        run(['bash','train_group.sh',25,64,160,18,.006],root/'primary.log',train_end)
    update()
    publish(select(completed()))
    for seed in seeds:
        evaluate(primary,seed,train_end)
    bench('public',42,'released',['--reference','zeng','.external/zeng-srgb/classifier.pth','.external/zeng-srgb/LUTs.pth',
          '--reference','uhdfour','.external/uhdfour-reference','.external/UHD_checkpoint.pt','--methods','zeng','uhdfour'],train_end)
    for cfg in plan():
        if time.time()>=train_end:break
        if run(['bash','train_group.sh',*cfg],root/'training.log',train_end):
            update()
            choice=select(completed())
            publish(choice)
            status('Validation choice',choice)
    chosen=select(completed())
    publish(chosen)
    if chosen['group']!=primary:
        for seed in seeds: evaluate(chosen['group'],seed,stop-180)
    update()
    status('Final validation choice',chosen)
    (root/'complete').touch()

if __name__=='__main__': main()

