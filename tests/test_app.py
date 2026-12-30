import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from aqos.app import app, Query, generate, status, home
from fastapi import HTTPException
import os
import json
from aqos import core
from tests.test_core import HW, generation

class API(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("AQOS_HTTP_TEST")=="1","requires local socket pairs")
    def test_requests(self):
        with TestClient(app) as client, patch("aqos.core.log"):
            self.assertEqual(client.get("/").status_code,200)
            self.assertEqual(client.get("/status").status_code,200)
            self.assertEqual(client.post("/generate",json={"prompt":" "}).status_code,422)
            route = core.route
            rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
            def dispatch(data, choose):
                return route(data,choose,lambda r,a:generation(r,"Paris"),lambda:HW,lambda:rows)
            with patch("aqos.core.route",side_effect=dispatch):
                req = {"prompt":"Capital of France?"}
                self.assertEqual(client.post("/generate",json=req).json()["answer"],"Paris")
                from aqos import artifacts
                rows.extend(dict(r, ready=True) for r in artifacts.catalog())
                preferred = rows[-1]["model_id"]
                response = client.post("/generate",json=dict(req, preferred_model=preferred))
                self.assertEqual(response.json()["selected_model"], preferred)
                self.assertEqual(client.post("/generate",json=dict(req,variant_id="q8")).json()["selected"],"q8")
                rows.clear()
                self.assertEqual(client.post("/generate",json=req).status_code,503)

    def test_exhausted_workers_return_503(self):
        route = core.route
        rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
        def dispatch(data, choose):
            return route(data, choose, lambda r,a: {"answer":"unverified"}, lambda:HW, lambda:rows)
        with patch("aqos.core.route",side_effect=dispatch), patch("aqos.core.log"):
            response = generate(Query(prompt="hello"))
            self.assertEqual(response.status_code, 503)
            self.assertEqual(len(json.loads(response.body)["attempts"]), 3)
            self.assertNotIn(b"unverified", response.body)

    def test_handlers(self):
        with patch("aqos.core.log"):
            self.assertEqual(home().path,"web/index.html")
            inventory = status()
            self.assertIn("unregistered_gguf", inventory)
            self.assertTrue(all(r["model_id"] for r in inventory["bank"]))
            with self.assertRaises(HTTPException):
                generate(Query(prompt=" "))
            with self.assertRaises(HTTPException) as error:
                generate(Query(prompt="hello", preferred_model="any", variant_id="q4"))
            self.assertEqual(error.exception.status_code, 422)
            rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
            route = core.route
            def dispatch(data, choose):
                return route(data,choose,lambda r,a:generation(r,"Paris"),lambda:HW,lambda:rows)
            with patch("aqos.core.route",side_effect=dispatch):
                req = Query(prompt="Capital of France?")
                response = generate(req)
                self.assertEqual(json.loads(response.body)["answer"],"Paris")
                rows.clear()
                self.assertEqual(generate(req).status_code,503)
