import socket, ssl, unittest
from unittest.mock import patch
from src.nugen.connectivity import check_https_connectivity

class ConnectivityDiagnosticTests(unittest.TestCase):
    def test_success_is_tls_only_and_sends_no_http(self):
        tls=type("Tls",(),{"version":lambda self:"TLSv1.3","__enter__":lambda self:self,"__exit__":lambda *a:None})()
        raw=type("Raw",(),{"__enter__":lambda self:self,"__exit__":lambda *a:None})()
        context=type("Context",(),{"wrap_socket":lambda self,*a,**k:tls})()
        with patch("src.nugen.connectivity.socket.getaddrinfo",return_value=[(1,2,3,4,("127.0.0.1",443))]), patch("src.nugen.connectivity.socket.create_connection",return_value=raw), patch("src.nugen.connectivity.ssl.create_default_context",return_value=context):
            result=check_https_connectivity()
        self.assertTrue(result["tls_verified"]); self.assertFalse(result["http_request_sent"])

    def test_diagnostic_categories(self):
        for error,category in [(socket.gaierror(-2,"hidden"),"dns"),(ConnectionRefusedError(111,"hidden"),"connection_refused"),(TimeoutError("hidden"),"timeout"),(ssl.SSLError("hidden"),"tls"),(PermissionError(10013,"hidden"),"local_socket_policy")]:
            with patch("src.nugen.connectivity.socket.getaddrinfo",side_effect=error): result=check_https_connectivity()
            self.assertEqual(result["error"]["category"],category)
            self.assertFalse(result["http_request_sent"])

if __name__=="__main__": unittest.main()
