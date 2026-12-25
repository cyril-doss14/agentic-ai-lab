import io
import json
import unittest
from unittest.mock import patch
import os
from agents import provider


class ProviderV2(unittest.TestCase):
    def call(self, prompt, result, base=provider.GROQ_BASE, model='openai/gpt-oss-20b', mode='cloud'):
        body = {'choices': [{'finish_reason':'stop', 'message': {'content':result, 'reasoning':'hidden internal trace'}}]}
        with patch.dict(os.environ, {'MODEL_NAME': model, 'MODEL_BASE_URL':base, 'MODEL_API_KEY':'synthetic-key'}, clear=True):
            with patch('agents.provider.build_opener') as op:
                op.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
                value = provider.model_callable(mode)(prompt)
                request = op.return_value.open.call_args.args[0]
                return value, json.loads(request.data), request

    def test_groq_array(self):
        value, payload, request = self.call('Select relevant fact IDs as a JSON array only for this question. fixture', '{"ids":["X"]}')
        self.assertEqual(json.loads(value), ['X'])
        self.assertEqual(payload['reasoning_effort'], 'low')
        self.assertEqual(payload['max_completion_tokens'],1024)
        self.assertEqual(len(payload['messages']),1)
        self.assertEqual(payload['messages'][0]['role'],'user')
        self.assertTrue(payload['response_format']['json_schema']['strict'])
        self.assertEqual(request.full_url, provider.GROQ_BASE+'/chat/completions')
        self.assertNotIn('reasoning',value)

    def test_groq_runbook(self):
        value,payload,_ = self.call('Select exactly one allowed runbook ID. evidence','{"runbook_id":"rollback_review"}')
        self.assertEqual(value,'rollback_review')
        self.assertEqual(payload['response_format']['json_schema']['schema']['required'],['runbook_id'])

    def test_bad_envelope(self):
        for val in ('{"ids":[22]}', '{"ids":[],"extra":"x"}', '[]'):
            with self.assertRaisesRegex(ValueError,'invalid restricted'):
                self.call('Choose bounded read-only evidence tools; fixture', val)

    def test_local_contract_no_key(self):
        val,payload,request = self.call('sample','["X"]',base='http://127.0.0.1:11434/v1',model='llama3.1:8b',mode='local')
        self.assertEqual(val,'["X"]')
        self.assertEqual(payload['max_tokens'],256)
        self.assertNotIn('Authorization',dict(request.header_items()))

    def test_arbitrary_cloud_rejected(self):
        with patch.dict(os.environ, {'MODEL_BASE_URL':'https://evil.test/v1','MODEL_NAME':'x','MODEL_API_KEY':'synthetic'}, clear=True):
            with self.assertRaises(ValueError):
                provider.model_callable('cloud')

    def test_redirect_denied(self):
        self.assertIsNone(provider.NoRedirect().redirect_request(None,None,None,None,None,None))
