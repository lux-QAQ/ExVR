from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "settings" / "model_manifest.json"

ProgressCallback = Callable[[str, str, int, int, str], None]


@dataclass(frozen=True)
class ModelFile:
    file_id: str
    name: str
    path: Path
    urls: tuple[str, ...]
    required: bool = True
    sha256: str = ""
    size: int = 0
    archive_member: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelFile":
        file_id = str(raw["id"])
        return cls(
            file_id=file_id,
            name=str(raw.get("name") or file_id),
            path=Path(str(raw["path"])),
            urls=tuple(str(url) for url in raw.get("urls", []) if str(url).strip()),
            required=bool(raw.get("required", True)),
            sha256=str(raw.get("sha256", "")).lower(),
            size=int(raw.get("size", 0) or 0),
            archive_member=str(raw.get("archive_member", "")),
        )


@dataclass(frozen=True)
class ModelGroup:
    group_id: str
    name: str
    description: str
    files: tuple[ModelFile, ...]
    primary_file: str
    config_path: tuple[str, ...]
    activation_path: tuple[str, ...]
    activation_values: tuple[str, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelGroup":
        files = tuple(ModelFile.from_dict(item) for item in raw.get("files", []))
        if not files:
            raise ValueError(f"Model group {raw.get('id')} has no files")
        primary_file = str(raw.get("primary_file") or files[0].file_id)
        return cls(
            group_id=str(raw["id"]),
            name=str(raw.get("name") or raw["id"]),
            description=str(raw.get("description", "")),
            files=files,
            primary_file=primary_file,
            config_path=tuple(str(part) for part in raw.get("config_path", [])),
            activation_path=tuple(str(part) for part in raw.get("activation_path", [])),
            activation_values=tuple(str(value) for value in raw.get("activation_values", [])),
        )

    def primary(self) -> ModelFile:
        for file in self.files:
            if file.file_id == self.primary_file:
                return file
        return self.files[0]


@dataclass(frozen=True)
class FileStatus:
    file_id: str
    name: str
    path: Path
    exists: bool
    valid: bool
    required: bool
    size: int
    message: str
    downloadable: bool


@dataclass(frozen=True)
class GroupStatus:
    group_id: str
    name: str
    state: str
    files: tuple[FileStatus, ...]
    description: str

    @property
    def is_ready(self) -> bool:
        return self.state == "ready"

    @property
    def needs_attention(self) -> bool:
        return self.state in {"missing", "partial", "invalid"}

    @property
    def downloadable(self) -> bool:
        return any(file.downloadable for file in self.files)


class ModelManifest:
    def __init__(self, path: Path | str = DEFAULT_MANIFEST_PATH) -> None:
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as file:
            raw = json.load(file)
        self.groups = tuple(ModelGroup.from_dict(item) for item in raw.get("groups", []))
        self._group_map = {group.group_id: group for group in self.groups}

    def __iter__(self) -> Iterable[ModelGroup]:
        return iter(self.groups)

    def group(self, group_id: str) -> ModelGroup:
        try:
            return self._group_map[group_id]
        except KeyError as exc:
            raise KeyError(f"Unknown model group: {group_id}") from exc


class ModelDownloader:
    def __init__(
        self,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        root: Path | str = REPO_ROOT,
        use_system_proxy: bool = True,
        timeout: float = 60.0,
    ) -> None:
        self.root = Path(root)
        self.manifest = ModelManifest(manifest_path)
        self.timeout = timeout
        proxies = urllib.request.getproxies() if use_system_proxy else {}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))

    def target_path(self, file: ModelFile) -> Path:
        return file.path if file.path.is_absolute() else self.root / file.path

    def group_status(self, group_id: str) -> GroupStatus:
        group = self.manifest.group(group_id)
        return self._group_status(group)

    def all_statuses(self) -> list[GroupStatus]:
        return [self._group_status(group) for group in self.manifest]

    def any_required_missing(self, config: dict[str, Any] | None = None) -> bool:
        for group in self.manifest:
            if not self.is_group_expected(group, config):
                continue
            if self._group_status(group).needs_attention:
                return True
        return False

    def is_group_expected(self, group: ModelGroup, config: dict[str, Any] | None = None) -> bool:
        if not group.activation_path or config is None:
            return True
        value: Any = config
        for key in group.activation_path:
            if not isinstance(value, dict) or key not in value:
                return False
            value = value[key]
        if not group.activation_values:
            return bool(value)
        return str(value) in group.activation_values

    def download_group(self, group_id: str, progress: ProgressCallback | None = None) -> GroupStatus:
        group = self.manifest.group(group_id)
        errors = []
        for file in group.files:
            if not file.urls:
                if file.required:
                    errors.append(f"{file.name}: no download URL configured")
                continue
            try:
                self._download_file(group, file, progress)
            except Exception as exc:
                errors.append(f"{file.name}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))
        return self._group_status(group)

    def delete_group(self, group_id: str) -> GroupStatus:
        group = self.manifest.group(group_id)
        for file in group.files:
            path = self.target_path(file)
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            part = path.with_name(path.name + ".part")
            try:
                part.unlink()
            except FileNotFoundError:
                pass
        self._remove_empty_group_dirs(group)
        return self._group_status(group)

    def apply_group_to_config(self, config: dict[str, Any], group_id: str) -> bool:
        group = self.manifest.group(group_id)
        if not group.config_path:
            return False
        status = self._group_status(group)
        if not status.is_ready:
            return False
        target = config
        for key in group.config_path[:-1]:
            target = target.setdefault(key, {})
        primary_path = group.primary().path.as_posix()
        target[group.config_path[-1]] = primary_path
        return True

    def _group_status(self, group: ModelGroup) -> GroupStatus:
        files = tuple(self._file_status(file) for file in group.files)
        required = [file for file in files if file.required]
        if required and all(file.exists and file.valid for file in required):
            state = "ready"
        elif any(file.exists and not file.valid for file in required):
            state = "invalid"
        elif any(file.exists for file in required):
            state = "partial"
        else:
            state = "missing"
        return GroupStatus(group.group_id, group.name, state, files, group.description)

    def _file_status(self, file: ModelFile) -> FileStatus:
        path = self.target_path(file)
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        valid = exists
        message = "Ready" if exists else "Missing"
        if exists and file.size and size != file.size:
            valid = False
            message = f"Size mismatch: {size} != {file.size}"
        if exists and valid and file.sha256:
            actual = self._sha256(path)
            valid = actual == file.sha256
            if not valid:
                message = "SHA256 mismatch"
        return FileStatus(
            file_id=file.file_id,
            name=file.name,
            path=path,
            exists=exists,
            valid=valid,
            required=file.required,
            size=size,
            message=message,
            downloadable=bool(file.urls),
        )

    def _download_file(self, group: ModelGroup, file: ModelFile, progress: ProgressCallback | None) -> None:
        target = self.target_path(file)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".download", dir=str(target.parent))
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            last_error = None
            for url in file.urls:
                try:
                    self._download_url(group, file, url, temp_path, progress)
                    break
                except Exception as exc:
                    last_error = exc
                    try:
                        temp_path.unlink()
                    except FileNotFoundError:
                        pass
            else:
                raise RuntimeError(last_error or "download failed")

            if file.archive_member:
                self._extract_archive_member(temp_path, file.archive_member, target)
                temp_path.unlink(missing_ok=True)
            else:
                self._replace_atomic(temp_path, target)
            self._validate_download(file, target)
        finally:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass

    def _download_url(
        self,
        group: ModelGroup,
        file: ModelFile,
        url: str,
        target: Path,
        progress: ProgressCallback | None,
    ) -> None:
        request = urllib.request.Request(url, headers={"User-Agent": "ExVR-ModelDownloader/1.0"})
        with self.opener.open(request, timeout=self.timeout) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with target.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress:
                        progress(group.group_id, file.file_id, downloaded, total, "downloading")
        if progress:
            progress(group.group_id, file.file_id, downloaded, total, "downloaded")

    def _extract_archive_member(self, archive_path: Path, member_name: str, target: Path) -> None:
        with zipfile.ZipFile(archive_path) as archive:
            member = self._find_zip_member(archive, member_name)
            fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=str(target.parent))
            os.close(fd)
            temp_path = Path(temp_name)
            try:
                with archive.open(member, "r") as source, temp_path.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                self._replace_atomic(temp_path, target)
            finally:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass

    def _find_zip_member(self, archive: zipfile.ZipFile, member_name: str) -> str:
        normalized = member_name.replace("\\", "/").strip("/")
        names = archive.namelist()
        for name in names:
            if name.replace("\\", "/").strip("/") == normalized:
                return name
        for name in names:
            if name.replace("\\", "/").endswith("/" + normalized) or Path(name).name == normalized:
                return name
        raise FileNotFoundError(f"Archive member not found: {member_name}")

    def _validate_download(self, file: ModelFile, target: Path) -> None:
        if not target.exists() or target.stat().st_size <= 0:
            raise RuntimeError(f"Downloaded file is empty: {target}")
        if file.size and target.stat().st_size != file.size:
            raise RuntimeError(f"Size mismatch for {target}")
        if file.sha256 and self._sha256(target) != file.sha256:
            raise RuntimeError(f"SHA256 mismatch for {target}")

    def _replace_atomic(self, source: Path, target: Path) -> None:
        part = target.with_name(target.name + ".part")
        source.replace(part)
        part.replace(target)

    def _remove_empty_group_dirs(self, group: ModelGroup) -> None:
        for file in group.files:
            path = self.target_path(file).parent
            while path != self.root and path.exists():
                try:
                    path.rmdir()
                except OSError:
                    break
                path = path.parent

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
