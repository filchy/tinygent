from tiny_prompter import TinyPrompterClient
from tinygent.logging import setup_logger

logging = setup_logger('debug')


def main():
    client = TinyPrompterClient(
        1,
        'http://localhost:9090',
        'jFYYdLeBuc4zfsq1WN8QzGnHVjSseiv1TFYWcUVsaI0',
        'YM5nMvhRfYew7R5osPEqw-8-SoUiqWh2zIHNspoxwGY',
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
