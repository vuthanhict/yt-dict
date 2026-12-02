import sys,zlib,base64,re
vid,vtt=sys.argv[1],sys.argv[2]
t=open(vtt,encoding='utf-8').read()
t=re.sub(r'^(Kind|Language):.*\n','',t,flags=re.M)
c=zlib.compressobj(9,zlib.DEFLATED,-15);d=c.compress(t.encode())+c.flush()
print('#v='+vid+'&z='+base64.urlsafe_b64encode(d).decode().rstrip('='))
