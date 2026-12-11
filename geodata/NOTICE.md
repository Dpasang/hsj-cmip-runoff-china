# Water-resource region polygons

`WRR1.shp` — 10 primary water-resource regions of China (polygons).
`WRR2.shp` — 80 secondary water-resource regions of China (polygons).

Attribute `WRRCD` carries the region code; `WRRNM` the region name; `Shape_Leng` and
`Shape_Area` were recalculated in the source project.

## Coordinate reference system

The `.prj` declares a user-defined geographic system on a spheroid with a = 6 378 140 m and
1/f = 298.257, i.e. the Krasovsky 1940 ellipsoid used with the Beijing 1954 and Xi'an 1980
systems. The analysis code reprojects to EPSG:4326 before rasterising. The datum offset is
of the order of 100 m, well below the 0.25° grid spacing, and does not affect region
assignment. Do not treat these coordinates as WGS84 for surveying or fine-scale mapping.

## Provenance

Digitised version of the national water-resources zoning (全国水资源分区). The archived
copies were derived in 2010–2013 from a working vector copy rather than from an
authoritative published edition, and they carry no map approval number (审图号).

## Permitted use

These files are provided so that the regional aggregation in the associated manuscript can
be reproduced. They are intended for spatial aggregation and statistical analysis only.

They are not a cartographic product. In particular:

- do not use them as a base map;
- do not present the outer boundary of the polygons as a national boundary;
- any map published from these data is subject to Chinese map review requirements, and the
  responsibility for obtaining that review rests with the publisher of the map.

The MIT licence in the repository root applies to the code only, not to these files.

If you need an authoritative version of the zoning, consult the national standard
GB/T 23598 (水资源规划分区) and the official water-resources zoning documents.
