from runner import run

def main():
    # Three independent worlds; each world keeps its own replay state.
    for dev in range(3):
        run(f'caps/dev{dev}.npz', f'runs/dev{dev}', segments=4, steps=120)

if __name__ == '__main__':
    main()
