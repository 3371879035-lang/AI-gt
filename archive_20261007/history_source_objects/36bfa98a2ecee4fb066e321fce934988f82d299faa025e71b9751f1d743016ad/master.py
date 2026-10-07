from runner import run

def main():
    for dev in range(3):
        run(f'caps/dev{dev}.npz', f'runs/local_dev{dev}', segments=4, steps=120)

if __name__ == '__main__':
    main()
