import torch
from pathlib import Path
from lumalut.data import CachedPairs
from lumalut.resident import Resident
from torch.utils.data import DataLoader
for n in ("","320","480"):
    path = Path("data/prepared/scenes"+n+".json")
    tr=CachedPairs(path,'train',True)
    val=CachedPairs(path,'val')
    tr.entries=tr.entries[:103]
    val.entries=val.entries[:31]
    def generate(fast):
        torch.manual_seed(42)
        gen=torch.Generator().manual_seed(42)
        if fast:
            a,b=Resident(tr,24,"cuda",gen),Resident(val,24,"cuda")
        else:
            a,b=DataLoader(tr,batch_size=24,shuffle=True,generator=gen),DataLoader(val,batch_size=24)
        for epoch in range(2):
            for batch in [*a,*b]:
                for x in batch: yield x.cpu()
        yield torch.rand(100)
    orig=list(generate(False))
    assert all(torch.equal(x,y) for x,y in zip(orig,generate(True),strict=True))
    print(path,"identical dual epoch",len(orig))

