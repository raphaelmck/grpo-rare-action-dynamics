import os,time,torch
torch.set_num_threads(2)
print('mps',torch.backends.mps.is_available())
for l in (48,150):
    x=torch.randn(l,2048)
    w=torch.randn(6144,2048)
    for _ in range(3):y=x@w.T
    t=time.monotonic()
    for _ in range(60):y=x@w.T
    print(l,os.environ.get('VECLIB_MAXIMUM_THREADS'),(time.monotonic()-t)/60*115)
