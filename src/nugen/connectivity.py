"""Zero-credit DNS/TCP/TLS diagnostic. Sends no HTTP request and needs no API key."""
from __future__ import annotations
import socket, ssl, time
from typing import Any

def check_https_connectivity(host: str="api.nugen.in",port: int=443,timeout: float=8.0) -> dict[str,Any]:
    started=time.monotonic()
    try:
        addresses=socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)
        with socket.create_connection((host,port),timeout=timeout) as raw:
            context=ssl.create_default_context()
            with context.wrap_socket(raw,server_hostname=host) as tls:
                return {"host":host,"port":port,"dns_resolved":True,"address_count":len(addresses),
                        "tcp_connected":True,"tls_verified":True,"tls_version":tls.version(),
                        "http_request_sent":False,"elapsed_seconds":round(time.monotonic()-started,4),"error":None}
    except Exception as exc:
        reason=getattr(exc,"reason",exc)
        category="other"
        if isinstance(reason,socket.gaierror): category="dns"
        elif isinstance(reason,ssl.SSLError): category="tls"
        elif isinstance(reason,(TimeoutError,socket.timeout)): category="timeout"
        elif isinstance(reason,ConnectionRefusedError): category="connection_refused"
        elif isinstance(reason,PermissionError) or (isinstance(reason,OSError) and getattr(reason,"winerror",None)==10013): category="local_socket_policy"
        return {"host":host,"port":port,"dns_resolved":not isinstance(reason,socket.gaierror),
                "tcp_connected":False,"tls_verified":False,"http_request_sent":False,
                "elapsed_seconds":round(time.monotonic()-started,4),
                "error":{"category":category,"exception_type":type(exc).__name__,"reason_type":type(reason).__name__,
                         "socket_error_code":getattr(reason,"errno",None),"native_error_code":getattr(reason,"winerror",None)}}
