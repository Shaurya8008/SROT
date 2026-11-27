"""Phase 1: ward geometry + OSM static layers -> data/processed/ward_static.parquet"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.osm import fetch_osm_layers
from src.data.wards import load_wards
from src.features.static import compute_static
from src.utils.config import load_config, resolve

cfg = load_config()
wcfg = cfg["wards"]
wards = load_wards(resolve(wcfg["path"]), wcfg["id_col"], wcfg.get("name_col"), cfg["crs"]["storage"], cfg["crs"]["metric"])
print(f"{len(wards)} wards loaded. Check this against the ward count of the source you downloaded.")
layers = fetch_osm_layers(cfg["bbox"], resolve(cfg["paths"]["raw"]) / "osm")
static = compute_static(wards, layers["roads"], layers["industrial"], layers["construction"], layers["landfill"], cfg["crs"]["metric"])
static["ward_name"] = wards.set_index("ward").reindex(static["ward"])["ward_name"].values if "ward_name" in wards else None
out = resolve(cfg["paths"]["processed"]) / "ward_static.parquet"
static.to_parquet(out, index=False)
wards.drop(columns="geometry").to_parquet(resolve(cfg["paths"]["processed"]) / "ward_centroids.parquet", index=False)
print("wrote", out, "| null cells:", int(static.isna().sum().sum()))
