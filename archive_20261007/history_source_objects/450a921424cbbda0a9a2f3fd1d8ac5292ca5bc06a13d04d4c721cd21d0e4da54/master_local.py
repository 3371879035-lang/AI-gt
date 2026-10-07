from runner import run
if __name__=='__main__':
    for i in range(3): run(f'caps/dev{i}.npz',f'runs/local_dev{i}',4)
