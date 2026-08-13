from django.test import SimpleTestCase
from django.urls import resolve, reverse

from src.views import index


class UrlRoutingTests(SimpleTestCase):
    def test_root_resolves_to_the_index_view(self):
        match = resolve("/")

        self.assertEqual(match.func.view_class, index)

    def test_admin_urls_are_registered(self):
        self.assertEqual(reverse("admin:index"), "/admin/")

    def test_unknown_path_returns_404(self):
        response = self.client.get("/does-not-exist/")

        self.assertEqual(response.status_code, 404)
