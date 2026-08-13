from django.shortcuts import render
from django.views.generic import View
from django.contrib import messages

from .ml import is_real

TEMPLATE_NAME = 'index.html'


def render_index(request, news=''):
    return render(request, TEMPLATE_NAME, {'news': news})


class index(View):
    def get(self, request):
        return render_index(request)

    def post(self, request):
        text = request.POST.get('news')
        if is_real(text):
            messages.success(request, 'News is Real')
        else:
            messages.error(request, 'News is fake')
        return render_index(request, text)
