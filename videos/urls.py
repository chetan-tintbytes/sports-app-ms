from django.urls import path
from .views import FlyRunView, VerticalLeapView

urlpatterns = [
    path('fly-run/', FlyRunView.as_view(), name='fly-run'),
    path('vertical-leap/', VerticalLeapView.as_view(), name='vertical-leap'),
]