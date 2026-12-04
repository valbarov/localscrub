"""``python -m localscrub``: the same CLI as the ``localscrub`` command."""

from localscrub.cli import app

if __name__ == "__main__":
    app(prog_name="localscrub")
