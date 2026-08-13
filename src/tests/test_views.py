from unittest import mock

import pandas as pd
from django.test import SimpleTestCase

REAL_TITLES = [
    "Senate approves the federal budget for the coming fiscal year",
    "Central bank keeps interest rates unchanged after policy meeting",
    "Election commission publishes official turnout figures",
    "Parliament debates new education funding bill",
    "Government releases quarterly unemployment statistics",
    "Supreme court hears arguments in redistricting case",
    "Minister signs trade agreement with neighbouring country",
    "City council approves public transport expansion plan",
    "Regulator publishes report on banking sector stability",
    "Health department updates vaccination guidance for schools",
]

FAKE_TITLES = [
    "Shocking miracle cure discovered by aliens in secret lab",
    "Celebrity reveals miracle weight loss potion doctors hate",
    "Aliens secretly control the weather claims anonymous insider",
    "Miracle drink cures every disease overnight say bloggers",
    "Secret potion turns tap water into gold overnight",
    "Aliens spotted endorsing miracle diet potion on live stream",
    "Doctors hate this shocking secret miracle remedy",
    "Anonymous insider says aliens built the pyramids last week",
    "Shocking potion makes people immortal claims blogger",
    "Miracle aliens gold potion scam shocks the internet",
]


def fake_dataset():
    titles = []
    labels = []
    for real, fake in zip(REAL_TITLES, FAKE_TITLES):
        titles += [real, fake]
        labels += ["REAL", "FAKE"]
    return pd.DataFrame({"title": titles, "label": labels})


class IndexGetTests(SimpleTestCase):
    def test_get_renders_index_template_with_empty_news(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "index.html")
        self.assertEqual(response.context["news"], "")

    def test_get_does_not_read_the_dataset(self):
        with mock.patch("src.views.pd.read_csv") as read_csv:
            self.client.get("/")

        read_csv.assert_not_called()


class IndexPostTests(SimpleTestCase):
    def post_news(self, text):
        with mock.patch("src.views.pd.read_csv", return_value=fake_dataset()) as read_csv:
            response = self.client.post("/", {"news": text})
        self.read_csv = read_csv
        return response

    def test_post_renders_submitted_text_back_into_the_page(self):
        text = "Parliament debates new education funding bill"

        response = self.post_news(text)

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "index.html")
        self.assertEqual(response.context["news"], text)
        self.assertContains(response, text)

    def test_post_loads_the_dataset_once(self):
        self.post_news("Government releases quarterly unemployment statistics")

        self.read_csv.assert_called_once()

    def test_real_looking_news_produces_a_success_message(self):
        response = self.post_news("Central bank keeps interest rates unchanged after the policy meeting")

        messages = list(response.context["messages"])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].level_tag, "success")
        self.assertEqual(str(messages[0]), "News is Real")

    def test_fake_looking_news_produces_an_error_message(self):
        response = self.post_news("Shocking miracle potion from aliens cures every disease overnight")

        messages = list(response.context["messages"])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].level_tag, "error")
        self.assertEqual(str(messages[0]), "News is fake")

    def test_unknown_vocabulary_is_still_classified_without_error(self):
        response = self.post_news("zzzz qqqq wwww")

        messages = list(response.context["messages"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(messages), 1)
        self.assertIn(str(messages[0]), {"News is Real", "News is fake"})
