from runner import run

def main():
    for d in range(3):
        run(f'caps/dev{d}', f'runs/local_dev{d}', segments=4, steps=120)
if __name__=='__main__':
    main()
