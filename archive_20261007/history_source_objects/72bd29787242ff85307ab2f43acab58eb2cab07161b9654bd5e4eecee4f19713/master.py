from runner import run
def main():
    for d in range(3):
        run(f'/root/strict_program_dream_v13/caps/dev{d}.npz',f'/root/strict_program_dream_v13/runs/dev{d}',segments=4,steps=120)
if __name__=='__main__': main()
