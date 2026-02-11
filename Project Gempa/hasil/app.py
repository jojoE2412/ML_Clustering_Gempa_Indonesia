from flask import Flask, render_template, request
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATASET_DIR = os.path.join(BASE_DIR, 'datasets')
MAP_SAMPLE_SIZE = int(os.getenv('MAP_SAMPLE_SIZE', '2000'))
APP_DEBUG = os.getenv('APP_DEBUG', '0') == '1'
APP_HOST = os.getenv('APP_HOST', '127.0.0.1')
APP_PORT = int(os.getenv('APP_PORT', '5000'))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
GEO_PATH = os.path.join(BASE_DIR, 'data', 'indonesia_provinces.geojson')

# ===============================
# LOAD DATA & MODEL
# ===============================
df_pca_global = pd.read_csv(os.path.join(DATASET_DIR, 'pca_cluster_gempa.csv'))

kmeans = joblib.load(os.path.join(MODEL_DIR, 'model_kmeans_gempa.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler_gempa.pkl'))
pca = joblib.load(os.path.join(MODEL_DIR, 'pca.pkl'))

# Ringkasan jumlah data per cluster (untuk konteks output)
cluster_counts = (
    df_pca_global['cluster']
    .value_counts()
    .sort_index()
    .to_dict()
)

# Ringkasan statistik per cluster (magnitudo & kedalaman)
cluster_stats = {}
global_stats = {}
last_summary_error = None
map_background = None
map_bounds = {
    'lat_min': -11.2314,
    'lat_max': 5.9994,
    'lon_min': 95.0024,
    'lon_max': 140.9983
}
province_shapes = []
province_labels = []
last_pca_key = None
last_location_key = None
try:
    df_raw = pd.read_csv(
        os.path.join(DATASET_DIR, 'katalog_gempa_v2.tsv'),
        sep='\t',
        usecols=['latitude', 'longitude', 'magnitude', 'depth']
    )
    df_ml = df_raw.dropna().copy()
    X_scaled_full = scaler.transform(df_ml[['latitude', 'longitude', 'magnitude', 'depth']])
    df_ml['cluster'] = kmeans.predict(X_scaled_full)

    stats = (
        df_ml.groupby('cluster')[['magnitude', 'depth']]
        .agg(['mean', 'median', 'min', 'max'])
        .round(2)
    )
    cluster_stats = stats.to_dict()
    # jarak ke centroid untuk threshold stabilitas
    centers = kmeans.cluster_centers_
    distances = np.linalg.norm(X_scaled_full - centers[df_ml['cluster']], axis=1)
    p80, p90, p95 = np.percentile(distances, [80, 90, 95])

    global_stats = {
        'magnitude_mean': round(float(df_ml['magnitude'].mean()), 2),
        'magnitude_median': round(float(df_ml['magnitude'].median()), 2),
        'depth_mean': round(float(df_ml['depth'].mean()), 2),
        'depth_median': round(float(df_ml['depth'].median()), 2),
        'dist_p80': round(float(p80), 3),
        'dist_p90': round(float(p90), 3),
        'dist_p95': round(float(p95), 3)
    }

    df_map = df_raw[['latitude', 'longitude']]
    map_background = df_map.dropna().sample(
        n=min(MAP_SAMPLE_SIZE, len(df_map)),
        random_state=42
    )
except Exception:
    cluster_stats = {}
    global_stats = {}

# Pastikan key cluster_stats berbentuk int (JSON biasanya string)
def _normalize_cluster_stats(stats):
    if not isinstance(stats, dict):
        return stats
    # If keys are tuples like ('magnitude','mean'), convert to nested dict
    if stats and all(isinstance(k, (list, tuple)) for k in stats.keys()):
        nested = {}
        for (metric, agg), by_cluster in stats.items():
            nested.setdefault(metric, {}).setdefault(agg, {})
            if isinstance(by_cluster, dict):
                for k, v in by_cluster.items():
                    nested[metric][agg][int(k)] = v
        stats = nested
    fixed = {}
    for metric, agg_map in stats.items():
        if not isinstance(agg_map, dict):
            fixed[metric] = agg_map
            continue
        fixed_metric = {}
        for agg_name, by_cluster in agg_map.items():
            if isinstance(by_cluster, dict):
                fixed_metric[agg_name] = {
                    int(k): v for k, v in by_cluster.items()
                }
            else:
                fixed_metric[agg_name] = by_cluster
        fixed[metric] = fixed_metric
    return fixed

cluster_stats = _normalize_cluster_stats(cluster_stats)

def _polygon_centroid(coords):
    area = 0.0
    cx = 0.0
    cy = 0.0
    if len(coords) < 3:
        return None
    for i in range(len(coords) - 1):
        x0, y0 = coords[i]
        x1, y1 = coords[i + 1]
        cross = x0 * y1 - x1 * y0
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if area == 0:
        return None
    area *= 0.5
    cx /= (6.0 * area)
    cy /= (6.0 * area)
    return cx, cy, abs(area)

def _load_province_geojson():
    if not os.path.exists(GEO_PATH):
        return [], []

    with open(GEO_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    shapes = []
    labels = []

    for feat in data.get('features', []):
        props = feat.get('properties', {})
        name = (
            props.get('NAME_1') or
            props.get('name') or
            props.get('Nama') or
            props.get('provinsi') or
            'Provinsi'
        )

        geom = feat.get('geometry', {})
        gtype = geom.get('type')
        coords = geom.get('coordinates', [])

        centroids = []
        if gtype == 'Polygon':
            polys = [coords]
        elif gtype == 'MultiPolygon':
            polys = coords
        else:
            polys = []

        for poly in polys:
            if not poly:
                continue
            outer = poly[0]
            shapes.append(outer)
            centroid = _polygon_centroid(outer)
            if centroid:
                centroids.append(centroid)

        if centroids:
            total_area = sum(c[2] for c in centroids)
            if total_area > 0:
                cx = sum(c[0] * c[2] for c in centroids) / total_area
                cy = sum(c[1] * c[2] for c in centroids) / total_area
                labels.append((name, cx, cy))

    return shapes, labels

province_shapes, province_labels = _load_province_geojson()
# ===============================
# PENJELASAN CLUSTER
# ===============================
cluster_names = {
    0: "Magnitudo Rendah",
    1: "Magnitudo Menengah",
    2: "Aktivitas Tinggi",
    3: "Kedalaman Lebih Dalam"
}

cluster_desc = {
    0: "Umumnya bermagnitudo kecil–sedang dalam pola data.",
    1: "Bermagnitudo menengah dengan karakteristik lokasi/kedalaman tertentu.",
    2: "Kelompok dengan pola aktivitas lebih tinggi pada data historis.",
    3: "Cenderung memiliki kedalaman lebih besar dibanding cluster lain."
}

def build_cluster_summary(cluster_id):
    global global_stats
    global last_summary_error
    last_summary_error = None
    local_stats = _normalize_cluster_stats(cluster_stats)
    if not local_stats or 'magnitude' not in local_stats or 'depth' not in local_stats:
        try:
            df_raw = pd.read_csv(
                os.path.join(DATASET_DIR, 'katalog_gempa_v2.tsv'),
                sep='\t',
                usecols=['latitude', 'longitude', 'magnitude', 'depth']
            )
            df_ml = df_raw.dropna().copy()
            X_scaled_full = scaler.transform(df_ml[['latitude', 'longitude', 'magnitude', 'depth']])
            df_ml['cluster'] = kmeans.predict(X_scaled_full)
            stats = (
                df_ml.groupby('cluster')[['magnitude', 'depth']]
                .agg(['mean', 'median', 'min', 'max'])
                .round(2)
            )
            local_stats = _normalize_cluster_stats(stats.to_dict())
            globals()['cluster_stats'] = local_stats
        except Exception:
            last_summary_error = "Gagal hitung cluster_stats"
            return None
    if not global_stats:
        try:
            df_raw = pd.read_csv(
                os.path.join(DATASET_DIR, 'katalog_gempa_v2.tsv'),
                sep='\t',
                usecols=['magnitude', 'depth']
            )
            df_ml = df_raw.dropna().copy()
            global_stats = {
                'magnitude_mean': round(float(df_ml['magnitude'].mean()), 2),
                'magnitude_median': round(float(df_ml['magnitude'].median()), 2),
                'depth_mean': round(float(df_ml['depth'].mean()), 2),
                'depth_median': round(float(df_ml['depth'].median()), 2)
            }
        except Exception:
            last_summary_error = "Gagal hitung global_stats"
            return None

    try:
        def _get_stat(metric, agg, cid):
            by_cluster = local_stats[metric][agg]
            if cid in by_cluster:
                return by_cluster[cid]
            if str(cid) in by_cluster:
                return by_cluster[str(cid)]
            if int(cid) in by_cluster:
                return by_cluster[int(cid)]
            raise KeyError(f"cluster {cid} not found")

        mag_mean = _get_stat('magnitude', 'mean', cluster_id)
        depth_mean = _get_stat('depth', 'mean', cluster_id)
        gmag = global_stats.get('magnitude_mean')
        gdepth = global_stats.get('depth_mean')

        if gmag is None or gdepth is None:
            return None

        def _compare(a, b, eps=0.05):
            if abs(a - b) <= eps:
                return "sekitar sama"
            return "lebih kecil" if a < b else "lebih besar"

        def _compare_depth(a, b, eps=1.0):
            if abs(a - b) <= eps:
                return "sekitar sama"
            return "lebih dangkal" if a < b else "lebih dalam"

        mag_rel = _compare(mag_mean, gmag)
        depth_rel = _compare_depth(depth_mean, gdepth)

        if depth_mean < 70:
            depth_band = "dangkal"
        elif depth_mean < 300:
            depth_band = "menengah"
        else:
            depth_band = "dalam"

        summary = (
            f"Secara umum, kelompok ini memiliki magnitudo {mag_rel} dari rata-rata "
            f"dan kedalaman cenderung {depth_band} ({depth_rel} dari rata-rata)."
        )
        stats_line = (
            f"Rata-rata magnitudo {mag_mean} dan kedalaman {depth_mean} km, "
            f"sehingga pola utamanya terlihat pada kombinasi magnitudo–kedalaman."
        )
        if cluster_id == 0:
            meaning = (
                "Artinya: ini kelompok gempa kecil–sedang yang cukup sering muncul "
                "dalam data, biasanya terasa ringan hingga sedang dan jarang menimbulkan "
                "dampak besar."
            )
        elif cluster_id == 1:
            meaning = (
                "Artinya: gempa bermagnitudo menengah yang lebih mudah terasa, "
                "dampaknya sangat dipengaruhi oleh lokasi dan kedalaman kejadian."
            )
        elif cluster_id == 2:
            meaning = (
                "Artinya: kelompok dengan pola aktivitas lebih tinggi pada data historis, "
                "menandakan kejadian relatif sering sehingga perlu perhatian di area terkait."
            )
        else:
            meaning = (
                "Artinya: gempa relatif dalam, sering terkait zona subduksi, "
                "biasanya kurang terasa di permukaan namun tetap penting dipantau."
            )
        return {
            'summary': summary,
            'stats': stats_line,
            'meaning': meaning
        }
    except Exception as e:
        last_summary_error = f"Gagal ambil stats cluster: {e}"
        return None

# ===============================
# FUNGSI PLOT PCA
# ===============================
def generate_pca_plot(user_pca=None):
    global last_pca_key
    path = os.path.join(app.static_folder, 'pca_plot.png')

    if user_pca is None:
        if os.path.exists(path):
            return path
    else:
        # Hindari render ulang jika input user sama.
        current_key = tuple(np.round(user_pca.flatten(), 4).tolist())
        if last_pca_key == current_key and os.path.exists(path):
            return path
        last_pca_key = current_key

    plt.figure(figsize=(6, 5))

    sns.scatterplot(
        data=df_pca_global,
        x='PCA1',
        y='PCA2',
        hue='cluster',
        palette='Set1',
        s=10,
        alpha=0.6,
        legend=True
    )

    # === TITIK INPUT USER (AMAN) ===
    if user_pca is not None and user_pca.shape[1] >= 2:
        plt.scatter(
            user_pca[0, 0],
            user_pca[0, 1],
            color='black',
            marker='X',
            s=120,
            label='Input User'
        )

    plt.title('Visualisasi Cluster Gempa (PCA)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Cluster', loc='best')


    os.makedirs(app.static_folder, exist_ok=True)
    plt.savefig(path, dpi=110)
    plt.close()

    return path

def generate_location_plot(user_point=None):
    global last_location_key
    path = os.path.join(app.static_folder, 'location_plot.png')

    if user_point is None:
        if os.path.exists(path):
            if not province_labels:
                return path
            if os.path.exists(GEO_PATH):
                if os.path.getmtime(path) >= os.path.getmtime(GEO_PATH):
                    return path
    else:
        current_key = tuple(np.round(np.array(user_point).flatten(), 4).tolist())
        if last_location_key == current_key and os.path.exists(path):
            return path
        last_location_key = current_key

    plt.figure(figsize=(6, 4))

    if province_shapes:
        for ring in province_shapes:
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            plt.plot(xs, ys, color='#334155', linewidth=0.4, alpha=0.6)

    if province_labels:
        for name, x, y in province_labels:
            plt.text(
                x, y, name,
                fontsize=6,
                color='#1f2937',
                alpha=0.9,
                ha='center',
                va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.6)
            )

    if map_background is not None:
        plt.scatter(
            map_background['longitude'],
            map_background['latitude'],
            s=3,
            alpha=0.2,
            color='#9aa4b2',
            label='Data Historis (sample)'
        )

    if user_point is not None:
        plt.scatter(
            user_point[0],
            user_point[1],
            color='#ef4444',
            marker='X',
            s=120,
            label='Input User'
        )

    plt.title('Lokasi Gempa (Lat/Long)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.xlim(map_bounds['lon_min'], map_bounds['lon_max'])
    plt.ylim(map_bounds['lat_min'], map_bounds['lat_max'])
    plt.legend(loc='best')

    os.makedirs(app.static_folder, exist_ok=True)
    plt.savefig(path, dpi=110)
    plt.close()

    return path

def cluster_confidence(X_scaled, cluster):
    center = kmeans.cluster_centers_[cluster]
    distance = np.linalg.norm(X_scaled - center)

    # konversi ke skala sederhana
    if distance < 1:
        label = "Sangat yakin"
    elif distance < 2:
        label = "Cukup yakin"
    else:
        label = "Kurang yakin"

    return label, float(distance)

# ===============================
# ROUTE UTAMA
# ===============================
@app.route('/', methods=['GET', 'POST'])
def index():
    cluster = None
    explanation = None
    depth_label = None
    confidence=None
    confidence_distance=None
    cluster_summary = None
    location_plot = generate_location_plot()

    pca_plot = generate_pca_plot()

    if request.method == 'POST':
        try:
            latitude = float(request.form['latitude'])
            longitude = float(request.form['longitude'])
            magnitude = float(request.form['magnitude'])
            depth = float(request.form['depth'])

            # ===== INPUT USER =====
            X = np.array([[latitude, longitude, magnitude, depth]])
            X_scaled = scaler.transform(X)

            cluster = int(kmeans.predict(X_scaled)[0])

            # ===== KATEGORI KEDALAMAN (RULE BASED) =====
            if depth <= 70:
                depth_label = "Dangkal"
            elif depth <= 300:
                depth_label = "Menengah"
            else:
                depth_label = "Dalam"

            explanation = f"{cluster_names[cluster]} — {cluster_desc[cluster]}"
            cluster_summary = build_cluster_summary(cluster)
            if cluster_summary is None:
                # Fallback: hitung global_stats jika kosong, lalu coba lagi
                try:
                    df_raw = pd.read_csv(
                        os.path.join(DATASET_DIR, 'katalog_gempa_v2.tsv'),
                        sep='\t',
                        usecols=['magnitude', 'depth']
                    )
                    df_ml = df_raw.dropna().copy()
                    global global_stats
                    global_stats = {
                        'magnitude_mean': round(float(df_ml['magnitude'].mean()), 2),
                        'magnitude_median': round(float(df_ml['magnitude'].median()), 2),
                        'depth_mean': round(float(df_ml['depth'].mean()), 2),
                        'depth_median': round(float(df_ml['depth'].median()), 2)
                    }
                    cluster_summary = build_cluster_summary(cluster)
                except Exception:
                    pass

            # CONFIDENCE
            confidence, confidence_distance = cluster_confidence(X_scaled, cluster)

            # ===== PCA USER =====
            user_pca = pca.transform(X_scaled)
            pca_plot = generate_pca_plot(user_pca)
            location_plot = generate_location_plot((longitude, latitude))

        except Exception as e:
            explanation = f"Terjadi error: {e}"



    return render_template(
        'index.html',
        cluster=cluster,
        explanation=explanation,
        depth_label=depth_label,
        confidence=confidence,
        confidence_distance=confidence_distance,
        cluster_names=cluster_names,
        cluster_desc=cluster_desc,
        cluster_counts=cluster_counts,
        cluster_stats=cluster_stats,
        global_stats=global_stats,
        pca_plot=pca_plot,
        location_plot=location_plot,
        has_province_labels=bool(province_labels),
        cluster_summary=cluster_summary,
        summary_error=last_summary_error
    )

# ===============================
# RUN
# ===============================
if __name__ == '__main__':
    app.run(host=APP_HOST, port=APP_PORT, debug=APP_DEBUG, use_reloader=False)
