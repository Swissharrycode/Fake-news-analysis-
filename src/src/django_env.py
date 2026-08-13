"""Shared helpers for bootstrapping the Django settings environment."""
import os

DJANGO_SETTINGS_MODULE = 'src.settings'


def setup_environment():
    """Point Django at this project's settings module unless already set."""
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', DJANGO_SETTINGS_MODULE)
