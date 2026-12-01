"""Build with: maturin develop --release --features python"""
from baby_looped_moe import BabyLoopedMoeNetwork

net = BabyLoopedMoeNetwork()                     # random init, defaults, GPU
print(net.num_params(), "stored params")

net.train_batch(["User: What is 2 plus 2?\nAI: 2 plus 2 is 4."])
print(net.generate("User: What is 2 plus 2?\nAI:", max_tokens=24, temperature=0.7))

stats = net.evolve_step()                        # one generate/gate cycle
print(stats)

net.save("checkpoints/python_ckpt")
net2 = BabyLoopedMoeNetwork.load("checkpoints/python_ckpt")
print(net2.generate("User: Hello!\nAI:", max_tokens=16, temperature=0.0))
