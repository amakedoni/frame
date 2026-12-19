"""Start one local Label Studio review profile and provision its two projects once."""

import argparse
from contextlib import closing
from hashlib import sha256
from html import escape
from pathlib import Path
from socket import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler
import json
import os
import secrets
import subprocess
import sys
import time
import venv
import webbrowser


ROOT = Path(__file__).resolve().parent
PROTOCOL = 'assisted-review-v1'
LS_VERSION = '1.23.2'
COHORTS = {'text_real': ('text', '100 комментариев', 'комментарии'),
           'road_real': ('roads', '73 снимка', 'дорожные снимки')}


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temporary = path.with_suffix('.next')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def installed_command():
    for python in (Path(sys.executable), *(p / '.annotation-venv' / 'Scripts' / 'python.exe' for p in ROOT.parents)):
        if not python.is_file():
            continue
        studio = python.with_name('label-studio.exe' if os.name == 'nt' else 'label-studio')
        if not studio.is_file():
            continue
        check = subprocess.run([str(python), '-c',
                                f'from importlib.metadata import version; assert version("label-studio") == "{LS_VERSION}"'],
                               capture_output=True, check=False)
        if check.returncode == 0:
            return studio
    environment = ROOT / '.review-venv'
    bin_dir = environment / ('Scripts' if os.name == 'nt' else 'bin')
    python = bin_dir / ('python.exe' if os.name == 'nt' else 'python')
    studio = bin_dir / ('label-studio.exe' if os.name == 'nt' else 'label-studio')
    if not studio.is_file():
        print(f'Первый запуск. Устанавливается Label Studio {LS_VERSION} в папку архива.', flush=True)
        if not python.is_file():
            venv.EnvBuilder(with_pip=True).create(environment)
        subprocess.run([str(python), '-m', 'pip', 'install', f'label-studio=={LS_VERSION}'], check=True)
    return studio


def credential_file(state, role):
    path = state / 'login.json'
    if path.exists():
        return load(path)
    credentials = dict(email=f'frame-review-{role.lower()}@example.test', password=secrets.token_urlsafe(18),
                       api_token=secrets.token_hex(20))
    write(path, credentials)
    return credentials


class LocalStudio:
    def __init__(self, base, credentials):
        self.base = base
        self.authorization = 'Token ' + credentials['api_token']
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, *, method='GET', value=None, timeout=30):
        data = json.dumps(value, ensure_ascii=False).encode('utf-8') if value is not None else None
        headers = {'Authorization': self.authorization}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = Request(self.base+path, data=data, method=method, headers=headers)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f'Label Studio {method} {path}: HTTP {error.code}') from None

    def wait(self, process):
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError('Label Studio остановился. См. studio/server.log.')
            try:
                if self.request('/health/', timeout=1).get('status') == 'UP':
                    return
            except (OSError, RuntimeError, URLError):
                time.sleep(1)
        raise RuntimeError('Label Studio не успел запуститься. См. studio/server.log.')

    @staticmethod
    def list_items(value):
        return value['results'] if isinstance(value, dict) else value

    def prepare(self, manifest):
        profile = manifest['profile']
        role = profile['role']
        draft = profile['model_version']
        names = {}
        existing = self.list_items(self.request('/api/projects/?page_size=50'))
        for cohort, (kind, _, label) in COHORTS.items():
            title = f'Frame {role} — {label}'
            found = [p for p in existing if p['title'] == title]
            if len(found) > 1:
                raise RuntimeError(f'Повторяется название проекта {title}')
            if found:
                project = found[0]
            else:
                project = self.request('/api/projects/', method='POST', value=dict(
                    title=title, description='Индивидуальная проверка предложений ИИ. Submit делает человек.',
                    label_config=(ROOT / f'{kind}.xml').read_text(encoding='utf-8'), show_collab_predictions=True))
            id_ = project['id']
            expected = len(manifest['cohorts'][cohort])
            tasks = load(ROOT / 'tasks' / (cohort + '.json'))
            if len(tasks) != expected or any(len(t.get('predictions', [])) != 1 or t.get('annotations')
                                               or t['data']['frame_review_role'] != role for t in tasks):
                raise RuntimeError(f'Входные задания {title} нарушают структуру личного прохода.')
            # A fresh project receives Predictions only. Reopening the package preserves submitted annotations.
            current = self.request(f'/api/projects/{id_}/')
            if not current['task_number']:
                imported = self.request(f'/api/projects/{id_}/import?return_task_ids=true', method='POST', value=tasks)
                if (imported['task_count'], imported['prediction_count'], imported['annotation_count']) != (expected, expected, 0):
                    raise RuntimeError(f'Неполный импорт в {title}.')
                time.sleep(0.25)
            if kind == 'roads':
                stores = self.list_items(self.request(f'/api/storages/localfiles/?project={id_}'))
                photos = ROOT / 'images' / cohort
                if not any(Path(s['path']).resolve() == photos.resolve() for s in stores):
                    self.request('/api/storages/localfiles/', method='POST', value=dict(
                        title='Исходные снимки', project=id_, path=str(photos), use_blob_urls=True))
            current = self.request(f'/api/projects/{id_}/')
            if current['task_number'] != expected or current['total_predictions_number'] != expected:
                raise RuntimeError(f'Число заданий или предложений не совпадает с пакетом для {title}.')
            if not current['show_collab_predictions'] or current['model_version'] != draft:
                self.request(f'/api/projects/{id_}/', method='PATCH',
                             value=dict(show_collab_predictions=True, model_version=draft))
            verify = self.request(f'/api/projects/{id_}/')
            if not verify['show_collab_predictions'] or verify['model_version'] != draft:
                raise RuntimeError(f'Не удалось включить предразметку для {title}.')
            names[cohort] = dict(id=id_, url=f'{self.base}/projects/{id_}/data', tasks=expected,
                                 predictions=verify['total_predictions_number'], annotations=verify['total_annotations_number'])
            print(f"{title}: {expected} заданий, {verify['total_annotations_number']} отправлено.", flush=True)
        return names


def portal(path, role, projects):
    links = ''.join(f'<li><a href="{escape(projects[k]["url"], quote=True)}">{escape(display)}</a></li>'
                    for k, (_, display, _) in COHORTS.items())
    markup = f'''<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Проверка Frame {role}</title>
<style>body{{font:18px/1.5 system-ui,sans-serif;max-width:680px;margin:6vh auto;padding:0 16px;color:#17262e}}
a{{color:#12526b}}li{{margin:0.6em 0}}</style></head><body>
<h1>Проверка разметки · {role}</h1><p>Локальный логин и пароль показаны в окне START. При первом входе сохраните их в браузере.</p>
<ul>{links}</ul><p>В проекте нажмите Label All Tasks. Проверьте предложение, запишите активные секунды, отметьте «Проверено человеком» и нажмите Submit.</p>
<p>В конце каждого проекта выберите Export → JSON.</p></body></html>'''
    path.write_text(markup, encoding='utf-8', newline='\n')


def run_studio_child():
    from django.core.management import call_command
    from label_studio import server

    def run_local(host, port):
        # A local single-reviewer profile uses SQLite. Serial requests keep its
        # authenticated static assets and submissions from contending for the database.
        if host != '127.0.0.1':
            raise RuntimeError('The review profile must use the loopback interface.')
        call_command('runserver', '--noreload', '--nothreading', f'{host}:{port}')

    server._app_run = run_local
    return server.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--configure-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    manifest_path = ROOT / 'manifest.json'
    manifest = load(manifest_path)
    role = manifest['profile']['role']
    if manifest.get('mode') != PROTOCOL or role not in ('A','B') or set(manifest['cohorts']) != set(COHORTS):
        raise RuntimeError('Откройте личный пакет проверки Frame с одним проходом.')
    launcher = installed_command()
    port = args.port if args.port is not None else (8091 if role == 'A' else 8092)
    with closing(socket()) as probe:
        try:
            probe.bind(('127.0.0.1', port))
            port = probe.getsockname()[1]
        except OSError:
            raise RuntimeError('Локальный порт занят. Вернитесь в уже открытый START или задайте --port.') from None
    state = ROOT / 'studio'
    state.mkdir(exist_ok=True)
    pin = state / 'manifest.sha256'
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    if pin.exists() and pin.read_text(encoding='ascii').strip() != digest:
        raise RuntimeError('Содержимое пакета изменилось. Распакуйте новую версию в отдельную папку.')
    pin.write_text(digest+'\n', encoding='ascii')
    credentials = credential_file(state, role)
    env = dict(os.environ, LABEL_STUDIO_BASE_DATA_DIR=str(state), LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=str(ROOT),
               LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED='true', LABEL_STUDIO_COLLECT_ANALYTICS='false',
               LABEL_STUDIO_USERNAME=credentials['email'], LABEL_STUDIO_PASSWORD=credentials['password'],
               LABEL_STUDIO_USER_TOKEN=credentials['api_token'])
    python = launcher.with_name('python.exe' if os.name == 'nt' else 'python')
    cmd = [str(python), str(Path(__file__).resolve()), '--studio-child', 'start', '--data-dir', str(state),
           '--no-browser', '--internal-host', '127.0.0.1', '--port', str(port),
           '--enable-legacy-api-token', '--log-level', 'WARNING']
    with (state / 'server.log').open('ab') as log:
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            client = LocalStudio(f'http://127.0.0.1:{port}', credentials)
            client.wait(process)
            projects = client.prepare(manifest)
            write(state / 'projects.json', projects)
            if args.configure_only:
                return
            print(f"Локальный вход: {credentials['email']}\nПароль: {credentials['password']}", flush=True)
            page = state / 'open.html'
            portal(page, role, projects)
            if not args.no_browser:
                webbrowser.open(page.as_uri())
            print('Держите это окно открытым во время проверки. Для выхода нажмите Ctrl+C.', flush=True)
            process.wait()
        except KeyboardInterrupt:
            pass
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    try:
        if sys.argv[1:2] == ['--studio-child']:
            del sys.argv[1]
            raise SystemExit(run_studio_child())
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'Ошибка запуска: {error}', file=sys.stderr)
        raise SystemExit(1)
