from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Lock
import base64
import json
import os
import traceback
from PIL import Image

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / 'examples'
WEIGHTS = Path(os.getenv('A4_WEIGHTS', HERE / 'weights'))
FOLDS = [WEIGHTS / f'fold_{i}' / 'best.pt' for i in range(5)]
LOCK = Lock()
PORT = 8795
LIMIT = 10 * 1024 * 1024
SIDES = ['left', 'right']


def decode(data):
    if len(data) > LIMIT:
        raise ValueError
    with Image.open(BytesIO(data), formats=['JPEG','PNG']) as img:
        if img.width * img.height > 20000000:
            raise ValueError
        img.load()
        return img.convert('RGB')


def encode(img):
    out = BytesIO()
    img.save(out, 'JPEG', quality=94)
    return 'data:image/jpeg;base64,' + base64.b64encode(out.getvalue()).decode()


def branch_prediction(model, tensors):
    import torch
    # A4 calls the shared classifier left first, then right, then the bilateral head.
    outputs = []
    def capture(module, inputs, output):
        outputs.append(output)

    hooks = [head.register_forward_hook(capture) for head in (model.mono, model.bilateral)]
    try:
        logits, weights = model(*tensors, return_weights=True)
    finally:
        for hook in hooks:
            hook.remove()
    experts = torch.stack(outputs, dim=1)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(logits))
    torch.testing.assert_close((experts * weights).sum(1), logits)
    return {
        'scores': logits[0].sigmoid().numpy(),
        'weights': weights[0].T.numpy(),
        'probabilities': experts[0].T.sigmoid().numpy(),
    }


def analyze(images, label):
    import runtime_asl as rt
    import torch
    import numpy as np
    import cv2
    torch.set_num_threads(min(os.cpu_count() or 2, 4))
    cfg = rt.Config()
    preprocess = rt.Preprocessor(cfg)
    processed = [preprocess(img) for img in images]
    tensors = [rt.TF.normalize(rt.TF.to_tensor(img), [.485,.456,.406], [.229,.224,.225])[None] for img in processed]
    model = rt.make_model('A4', False, cfg).eval()
    folds, maps = [], []
    signature = None
    for path in FOLDS:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if not checkpoint['signature'] or signature and checkpoint['signature'] != signature:
            raise RuntimeError('Inconsistent experiment')
        signature = checkpoint['signature']
        config_path = path.with_name('run_config.json')
        if config_path.exists():
            meta = json.loads(config_path.read_text())
            if (meta['signature'] != signature or meta['scientific']['protocol'] != rt.PROTOCOL
                    or meta['scientific']['variant'] != 'A4'):
                raise RuntimeError('Wrong protocol')
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        if label is None:
            with torch.inference_mode():
                folds.append(branch_prediction(model, tensors))
        else:
            _, fused, _ = rt.layercam_pair(model, *tensors, label)
            maps.append(fused)
    if label is None:
        arrays = {key: np.stack([fold[key] for fold in folds]) for key in folds[0]}
        if not all(np.isfinite(values).all() for values in arrays.values()):
            raise RuntimeError('Invalid outputs')
        mean = {key: values.mean(axis=0).tolist() for key, values in arrays.items()}
        return {'scores': mean['scores'], 'branches': {
            'mean': mean,
            'folds': [{key: value.tolist() for key, value in fold.items()} for fold in folds]
        }}
    overlays = []
    for side,img in zip(SIDES,processed):
        cam = np.mean([item[side] for item in maps], axis=0)
        if cam.max() > 0:
            heat = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)[:,:,::-1]
            img = Image.fromarray(cv2.addWeighted(np.asarray(img),.6,heat,.4,0))
        overlays.append(encode(img))
    return {'maps':overlays}


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime='application/json', status=200):
        if not isinstance(data,bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/status':
            return self.send({'count':sum(p.is_file() for p in FOLDS), 'examples': all((EXAMPLES / f'{side}.jpg').is_file() for side in SIDES)})
        if self.path in ['/left','/right']:
            path = EXAMPLES / (self.path[1:] + '.jpg')
            if path.exists():
                return self.send(path.read_bytes(),'image/jpeg')
        for name,mime in [('/','text/html; charset=utf-8'),('/app.js','text/javascript'),('/style.css','text/css')]:
            if self.path == name:
                return self.send((HERE/(name.strip('/') or 'index.html')).read_bytes(),mime)
        self.send_error(404)

    def do_POST(self):
        if self.path not in ('/analyze','/preview') or self.headers.get('Origin') != f'http://127.0.0.1:{PORT}':
            return self.send_error(403)
        if self.path=='/analyze' and not all(p.is_file() for p in FOLDS):
            return self.send({'error':'Lengkapi lima checkpoint A4 untuk menjalankan prediksi.'},status=409)
        if not LOCK.acquire(False):
            return self.send({'error':'Model sedang digunakan. Coba lagi sesaat.'},status=429)
        try:
            size = int(self.headers.get('Content-Length',0))
            if not 0 < size <= 28000000:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            label = payload.get('label')
            if label is not None and (type(label)!=int or label not in range(8)):
                raise ValueError
            images = [decode(base64.b64decode(payload[s],validate=True)) for s in SIDES]
            if self.path == '/preview':
                import runtime_asl as rt
                preprocess = rt.Preprocessor(rt.Config())
                return self.send({'maps':[encode(preprocess(img)) for img in images]})
            self.send(analyze(images,label))
        except (OSError,ValueError,Image.DecompressionBombError):
            self.send({'error':'Periksa keterbacaan citra dan berkas model.'},status=400)
        except Exception:
            traceback.print_exc()
            self.send({'error':'Pemrosesan gagal. Periksa bobot A4 dan lingkungan Python.'},status=500)
        finally:
            LOCK.release()


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1',PORT),Handler) as http:
        print(f'http://127.0.0.1:{PORT}',flush=True)
        http.serve_forever()
