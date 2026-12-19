"""Factor sweeps share a reference Nano run per seed."""
from train import train
from pathlib import Path

def sweep():
    train(size="base", name="matched",steps=1000)
    for seed in (42,71,113):
        for context,heads in [(256,4),(64,4),(128,4),(256,1),(256,2),(256,8)]:
            name=f"c{context}h{heads}s{seed}"
            if not Path(f"results/{name}.json").exists():
                train(name=name,seed=seed,steps=300,interval=50,context=context,heads=heads)
    for tag in ("char","shakespeare"):
        train(name=tag,tag=tag)
    train(size="large",steps=1000)

if __name__=="__main__":
    sweep()

