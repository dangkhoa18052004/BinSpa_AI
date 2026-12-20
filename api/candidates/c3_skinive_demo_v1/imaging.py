"""Image validation and provider derivative. C3 always receives the raw bytes."""
import io
import warnings

from PIL import Image, ImageOps

from .errors import SafeError

MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000


def decode(data):
    if not data or len(data) > MAX_BYTES:
        raise SafeError('invalid_image_size')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ('JPEG', 'PNG', 'WEBP', 'MPO') or im.width * im.height > MAX_PIXELS:
                    raise SafeError('unsupported_image')
                original = [im.width, im.height]
                orientation = im.getexif().get(274, 1)
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                rgb.load()
                return rgb, {'original_size': original, 'exif_orientation': orientation,
                             'oriented_size': list(rgb.size), 'metadata_removed': True}
    except SafeError:
        raise
    except Exception:
        raise SafeError('invalid_image') from None


def derivative(data, spec):
    """Provider copy per the verified contract's `image` spec.

    EXIF orientation applied, metadata stripped, optional downscale only.
    Never upscales, sharpens, beautifies or synthesizes detail.
    """
    if not isinstance(spec, dict):
        raise SafeError('provider_image_spec_unverified')
    max_side = int(spec.get('max_side_px', 0) or 0)
    min_side = int(spec.get('min_side_px', 0) or 0)
    max_bytes = int(spec.get('max_bytes', 0) or 0)
    fmt = spec.get('format', 'JPEG')
    if fmt not in ('JPEG', 'PNG') or max_bytes <= 0:
        raise SafeError('provider_image_spec_unverified')
    im, transform = decode(data)
    ow, oh = im.size
    if max_side > 0:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if min_side and min(im.size) < min_side:
        raise SafeError('provider_image_too_small')
    out = io.BytesIO()
    im.save(out, fmt, **({'quality': 95} if fmt == 'JPEG' else {}))
    payload = out.getvalue()
    if len(payload) > max_bytes:
        raise SafeError('provider_image_too_large')
    transform.update(provider_size=list(im.size), scale_xy=[im.width / ow, im.height / oh], format=fmt,
                     coordinate_system='provider coordinates unverified; display separately')
    return payload, ('image/jpeg' if fmt == 'JPEG' else 'image/png'), transform
