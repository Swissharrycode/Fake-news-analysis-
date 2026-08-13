import os

from django.contrib import admin
from django.urls import path

from .views import index

ADMIN_URL = os.environ.get('DJANGO_ADMIN_URL', 'admin/')

urlpatterns = [
    path(ADMIN_URL, admin.site.urls),
    path('', index.as_view()),
]
