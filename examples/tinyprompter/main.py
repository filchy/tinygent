from tiny_prompter import TinyPrompterClient
from tinygent.logging import setup_logger

logging = setup_logger('debug')


def main():
    client = TinyPrompterClient(
        1,
        'http://localhost:9090',
        'cd15DXPc6ZKzJ2Y-Sp_-QqvswMf0oq2J58ddBHkGl2g',
        'kdMk4XjAMruVT-MRkyX-q-KVWxFC-AGm1a6-u_BdKVk',
    )
    client.start()

    prompt = client.storage.get_prompt(prompt_path='/folder_1/super_prompt')
    print(prompt)

    try:
        client.wait()
    finally:
        client.stop()


if __name__ == '__main__':
    main()
