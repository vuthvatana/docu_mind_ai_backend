"""Manage accounts (there is no "forgot password" email) and review rated answers.

From the backend folder, with the virtual environment active:

    python manage.py list-users
    python manage.py reset-password NAME
    python manage.py bad-answers
"""

import argparse
import getpass
import sys

from services import auth_service
from services.conversation_store import store


def show_bad_answers() -> None:
    """Print every question whose answer got a thumbs down, to improve or test the app with."""
    count = 0
    for conversation in store.list():
        for question, answer in zip(conversation.messages, conversation.messages[1:]):
            if answer.feedback == "down":
                count += 1
                print(f"--- {answer.created_at[:10]}, {answer.origin}, chat: {conversation.title}")
                print(f"Question: {question.content}\nAnswer: {answer.content}\n")
    print(f"Answers with a thumbs down: {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage DocuMind AI.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-users", help="show every account")
    commands.add_parser("reset-password", help="set a new password").add_argument("username")
    commands.add_parser("bad-answers", help="show the answers that got a thumbs down")
    args = parser.parse_args()

    if args.command == "bad-answers":
        sys.stdout.reconfigure(encoding="utf-8")  # Khmer text, also when sent to a file
        show_bad_answers()
        return 0

    if args.command == "list-users":
        for user in auth_service.list_users():
            print(user.username)
        return 0

    user = auth_service.find_user(args.username)
    if user is None:
        print(f"There is no account named {args.username!r}.")
        return 1
    password = getpass.getpass("New password (at least 8 characters): ")
    if len(password) < 8 or password != getpass.getpass("Repeat the password: "):
        print("The passwords are too short or do not match. Nothing was changed.")
        return 1
    auth_service.set_password(user.id, password)
    print(f"The password of {user.username} was changed, and the account is signed out everywhere.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
