"""Small HTTP client; no imports from the ML inference stack."""
import os
from urllib.parse import urlparse

import requests


class DashboardError(Exception):
    """A user-displayable API or data-contract error."""


class ApiClient:
    def __init__(self, base_url=None, transport=None):
        self.base_url = (base_url or os.environ.get('ENGINE_API_URL', 'http://127.0.0.1:8000')).rstrip('/')
        parsed = urlparse(self.base_url)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
                parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path):
            raise DashboardError('ENGINE_API_URL must be an HTTP(S) server origin.')
        self.transport = transport if transport is not None else requests

    def _get(self, path, params=None):
        try:
            response = self.transport.get(self.base_url + path, params=params, timeout=(3.05, 120))
        except requests.Timeout as exc:
            raise DashboardError('Backend request timed out. Check the API terminal and retry.') from exc
        except requests.RequestException as exc:
            raise DashboardError('Cannot reach the backend. Start Uvicorn and check the API address.') from exc
        if response.status_code != 200:
            messages = {404: 'Resource not found.', 422: 'Request rejected by API validation.',
                        503: 'Required backend data, model or service is unavailable.'}
            raise DashboardError(f'API HTTP {response.status_code}: ' + messages.get(response.status_code, 'Request failed. Check server logs.'))
        try:
            data = response.json()
        except ValueError as exc:
            raise DashboardError('Backend did not return valid JSON.') from exc
        if not isinstance(data, dict):
            raise DashboardError('Unexpected API response format.')
        return data

    def health(self):
        data = self._get('/health')
        if data.get('status') != 'ok' or data.get('check') != 'liveness' or data.get('dataset') != 'FD001' or data.get('split') != 'test' or data.get('research_only') is not True:
            raise DashboardError('Unexpected backend liveness or dataset configuration.')
        return data

    def fleet(self, capacity=20):
        if type(capacity) is not int or not 0 <= capacity <= 100:
            raise DashboardError('Review capacity must be an integer from 0 to 100.')
        return self._get('/api/v1/fleet', {'capacity': capacity})

    @staticmethod
    def _engine_path(engine_id):
        if type(engine_id) is not int or not 1 <= engine_id <= 2147483647:
            raise DashboardError('Engine ID must be a positive integer.')
        return f'/api/v1/engines/{engine_id}'

    def engine(self, engine_id):
        return self._get(self._engine_path(engine_id))

    def engine_history(self, engine_id):
        return self._get(self._engine_path(engine_id) + '/history')

    def explain(self, engine_id):
        return self._get(self._engine_path(engine_id) + '/explain')

    def _post(self, path, body):
        try:
            response = self.transport.post(self.base_url + path, json=body, timeout=(3.05, 120))
        except requests.RequestException as exc:
            raise ChatRequestError('Chat request failed; server state may have changed. Reset or start a new chat.') from exc
        if response.status_code != 200:
            message = 'Session expired or unavailable. Start a new chat.' if response.status_code == 404 else 'Chat request failed. Check the API terminal.'
            raise ChatRequestError(message, response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            raise ChatRequestError('Invalid chat response JSON; start a new chat.') from exc
        if not isinstance(data, dict):
            raise ChatRequestError('Unexpected chat response format.')
        return data

    def chat(self, question, session_id=None):
        body = {'question': question}
        if session_id is not None:
            body['session_id'] = session_id
        return self._post('/api/v1/copilot/chat', body)

    def reset_chat(self, session_id):
        return self._post('/api/v1/copilot/reset', {'session_id': session_id})

    def models(self):
        return self._get('/api/v1/models')


class ChatRequestError(DashboardError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code
