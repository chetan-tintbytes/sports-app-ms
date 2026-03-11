from django.shortcuts import render

# Create your views here.
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser
from rest_framework import status

from .services.fly_run import FlyRunService
from .services.vertical_leap import VerticalLeapService

ALLOWED_VIDEO_TYPES = [
    'video/mp4',
    'video/x-msvideo',
    'video/quicktime',
    'video/x-matroska',
]


class BaseVideoView(APIView):
    """
    Shared view base. Subclasses just set service_class.
    Adding a new sport = create a service + subclass this with service_class set.
    """
    parser_classes = [MultiPartParser]
    service_class = None

    def post(self, request):
        video_file = request.FILES.get('video')

        if not video_file:
            return Response(
                {'error': 'No video file provided. Send the file under the key "video".'},
                status=status.HTTP_400_BAD_REQUEST
            )

        if video_file.content_type not in ALLOWED_VIDEO_TYPES:
            return Response(
                {
                    'error': f'Unsupported file type: {video_file.content_type}.',
                    'allowed_types': ['mp4', 'avi', 'mov', 'mkv'],
                },
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            service = self.service_class()
            result = service.process(video_file, video_file.name)
            return Response(result, status=status.HTTP_200_OK)

        except ValueError as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_422_UNPROCESSABLE_ENTITY
            )
        except Exception as e:
            return Response(
                {'error': f'An unexpected error occurred: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class FlyRunView(BaseVideoView):
    service_class = FlyRunService


class VerticalLeapView(BaseVideoView):
    service_class = VerticalLeapService
