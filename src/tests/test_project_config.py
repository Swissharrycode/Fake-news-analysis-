import os
import sys
from unittest import mock

from django.test import SimpleTestCase

import manage
from src import asgi, settings, wsgi


class SettingsTests(SimpleTestCase):
    def test_root_urlconf_and_wsgi_application_point_at_the_project(self):
        self.assertEqual(settings.ROOT_URLCONF, "src.urls")
        self.assertEqual(settings.WSGI_APPLICATION, "src.wsgi.application")

    def test_messages_framework_is_wired_up(self):
        self.assertIn("django.contrib.messages", settings.INSTALLED_APPS)
        self.assertIn(
            "django.contrib.messages.middleware.MessageMiddleware", settings.MIDDLEWARE
        )
        self.assertIn(
            "django.contrib.messages.context_processors.messages",
            settings.TEMPLATES[0]["OPTIONS"]["context_processors"],
        )

    def test_templates_directory_is_configured(self):
        self.assertIn("templates", settings.TEMPLATES[0]["DIRS"])

    def test_sqlite_database_lives_in_the_project_directory(self):
        database = settings.DATABASES["default"]
        self.assertEqual(database["ENGINE"], "django.db.backends.sqlite3")
        self.assertEqual(os.path.basename(str(database["NAME"])), "db.sqlite3")


class ApplicationEntrypointTests(SimpleTestCase):
    def test_wsgi_and_asgi_expose_callable_applications(self):
        self.assertTrue(callable(wsgi.application))
        self.assertTrue(callable(asgi.application))


class ManageTests(SimpleTestCase):
    def test_main_delegates_to_django_with_the_project_settings(self):
        argv = ["manage.py", "check"]
        with mock.patch.object(sys, "argv", argv), mock.patch(
            "django.core.management.execute_from_command_line"
        ) as execute:
            manage.main()

        execute.assert_called_once_with(argv)
        self.assertEqual(os.environ["DJANGO_SETTINGS_MODULE"], "src.settings")

    def test_main_reports_a_missing_django_installation(self):
        real_import = __import__

        def missing_django(name, *args, **kwargs):
            if name == "django.core.management":
                raise ImportError("no django")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=missing_django):
            with self.assertRaises(ImportError) as raised:
                manage.main()

        self.assertIn("Couldn't import Django", str(raised.exception))
