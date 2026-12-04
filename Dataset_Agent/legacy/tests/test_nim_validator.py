"""Offline NIM protocol and file preservation tests; no API key needed."""
import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image

from src.tools.nim_validator import NIMImageClassifier, RateLimiter


class NIMTests(unittest.IsolatedAsyncioTestCase):
    def classifier(self, **kwargs):
        return NIMImageClassifier(api_key="test-key", **kwargs)

    def test_payload(self):
        payload = self.classifier()._payload(b"jpeg", "filter")
        self.assertEqual(payload["reasoning_budget"], 16384)
        self.assertEqual(payload["max_tokens"], 65536)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["top_p"], 0.95)
        url = payload["messages"][0]["content"][1]["image_url"]["url"]
        self.assertEqual(base64.b64decode(url.split(",")[1]), b"jpeg")

    def test_final_answer_separate_from_reasoning(self):
        response = {"choices": [{"message": {
            "reasoning_content": "Ignore this [false, false]",
            "content": '<think>Example [true, true]</think>\n```json\n[true, false]\n```',
        }, "finish_reason": "stop"}]}
        model = self.classifier()
        self.assertEqual(model._parse_grid_response(model._extract_text(response), 2), [True, False])

    def test_invalid_answers_are_errors(self):
        model = self.classifier()
        for text in ('["false", true]', '[true]', '[1, false]', 'not json'):
            with self.assertRaises(ValueError):
                model._parse_grid_response(text, 2)
        with self.assertRaises(ValueError):
            model._parse_response('{"is_relevant": "false"}')
        for content, finish in (('<think>unfinished', 'stop'), ('[true]', 'length'), ('', 'stop')):
            with self.assertRaises(ValueError):
                model._extract_text({"choices": [{"message": {"content": content}, "finish_reason": finish}]})

    def test_configuration(self):
        with self.assertRaises(ValueError):
            RateLimiter(0)
        with self.assertRaises(ValueError):
            self.classifier(max_tokens=128, reasoning_budget=1024)
        with patch.dict('os.environ', {'NVIDIA_API_KEY': ''}):
            with self.assertRaisesRegex(ValueError, 'NVIDIA_API_KEY'):
                NIMImageClassifier()

    async def test_request_retries_with_headers(self):
        model = self.classifier()
        request = httpx.Request('POST', model.invoke_url)
        retry = httpx.Response(429, headers={'Retry-After': '2'}, request=request)
        success = httpx.Response(200, request=request, json={"choices": [{"message": {"content": '[true, false]'}}]})
        client = AsyncMock()
        client.post.side_effect = [retry, success]
        model._rate_limiter.acquire = AsyncMock()
        with patch('src.tools.nim_validator.httpx.AsyncClient') as factory, patch('src.tools.nim_validator.asyncio.sleep', new_callable=AsyncMock) as sleep:
            factory.return_value.__aenter__.return_value = client
            self.assertEqual(await model._request(b'jpeg', 'filter'), '[true, false]')
            sleep.assert_awaited_once_with(2.0)
        self.assertEqual(model._rate_limiter.acquire.await_count, 2)
        call = client.post.call_args.kwargs
        self.assertEqual(call['headers']['Authorization'], 'Bearer test-key')

    async def test_auth_error_not_retried(self):
        model = self.classifier()
        client = AsyncMock()
        client.post.return_value = httpx.Response(401, request=httpx.Request('POST', model.invoke_url))
        model._rate_limiter.acquire = AsyncMock()
        with patch('src.tools.nim_validator.httpx.AsyncClient') as factory:
            factory.return_value.__aenter__.return_value = client
            with self.assertRaises(httpx.HTTPStatusError):
                await model._request(b'jpeg', 'filter')
        self.assertEqual(client.post.await_count, 1)

    async def test_grid_and_copy_preserve_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'raw'
            raw.mkdir()
            for name in ('a.jpg', 'b.jpg'):
                Image.new('RGB', (100, 100), 'red').save(raw / name)
            model = self.classifier(validated_dir=str(root / 'valid'), rejected_dir=str(root / 'reject'))
            model._request = AsyncMock(return_value='[true, false]')
            stats = await model.classify_directory(raw, 'cat')
            self.assertEqual((stats.correct, stats.incorrect, stats.errors), (1, 1, 0))
            self.assertTrue((root / 'valid/nim__cat/a.jpg').exists())
            self.assertTrue((root / 'reject/nim__cat/b.jpg').exists())
            self.assertEqual(len(list(raw.iterdir())), 2)
            data = model._request.call_args.args[0]
            import io
            self.assertEqual(Image.open(io.BytesIO(data)).size, (1024, 1024))

    async def test_errors_and_dry_run_do_not_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'raw'
            raw.mkdir()
            Image.new('RGB', (64, 64)).save(raw / 'a.jpg')
            model = self.classifier(validated_dir=str(root / 'valid'), rejected_dir=str(root / 'reject'))
            model._request = AsyncMock(return_value='invalid JSON')
            stats = await model.classify_directory(raw, 'cat')
            self.assertEqual((stats.correct, stats.incorrect, stats.errors), (0, 0, 1))
            model._request = AsyncMock(return_value='{"is_relevant": true}')
            stats = await model.classify_directory(raw, 'cat', move_files=False)
            self.assertEqual(stats.correct, 1)
            self.assertFalse((root / 'valid').exists())
            self.assertFalse((root / 'reject').exists())
            self.assertTrue((raw / 'a.jpg').exists())

    async def test_grid_api_failure_leaves_batch_unclassified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'raw'
            raw.mkdir()
            for name in ('a.jpg', 'b.jpg'):
                Image.new('RGB', (64, 64)).save(raw / name)
            model = self.classifier(validated_dir=str(root / 'valid'), rejected_dir=str(root / 'reject'))
            model._request = AsyncMock(side_effect=httpx.ReadTimeout('timeout'))
            stats = await model.classify_directory(raw, 'cat')
            self.assertEqual((stats.correct, stats.incorrect, stats.errors), (0, 0, 2))
            self.assertFalse((root / 'valid').exists())
            self.assertFalse((root / 'reject').exists())


if __name__ == '__main__':
    unittest.main()
