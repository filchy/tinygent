from tiny_prompter import TinyPrompterClient
from tinygent.logging import setup_logger

logging = setup_logger('debug')


def main():
    client = TinyPrompterClient(
        1,
        'http://localhost:9090',
        '05E-swHrCumwV1aEJJF8hlyK_4bfDcVo9f1bjQIoO5E',
        'sdhzufqimUb3sWlHqvKiYrZKXLN98zxzMgYUQkjBiJM',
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
