from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
import zarr
from datatree import DataTree
from ome_zarr.format import Format
from ome_zarr.io import ZarrLocation
from ome_zarr.reader import Label, Multiscales, Node, Reader
from ome_zarr.types import JSONDict
from ome_zarr.writer import _get_valid_axes
from ome_zarr.writer import write_image as write_image_ngff
from ome_zarr.writer import write_labels as write_labels_ngff
from ome_zarr.writer import write_multiscale as write_multiscale_ngff
from ome_zarr.writer import write_multiscale_labels as write_multiscale_labels_ngff
from xarray import DataArray

from spatialdata._io import SpatialDataFormatV01
from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    _iter_multiscale,
    overwrite_coordinate_transformations_raster,
)
from spatialdata._io.format import CurrentRasterFormat
from spatialdata.models._utils import get_channels
from spatialdata.transformations._utils import (
    _get_transformations,
    _get_transformations_xarray,
    _set_transformations,
    compute_coordinates,
)


def _read_multiscale(store: Union[str, Path], raster_type: Literal['image',
    'labels'], fmt: SpatialDataFormatV01=CurrentRasterFormat()) ->Union[
    DataArray, DataTree]:
    """TODO: Implement this function"""
    # Open the zarr store
    location = ZarrLocation(store)
    reader = Reader(location)
    
    # Get the root node
    node = list(reader())[0]
    
    # Check if it's multiscale data
    multiscales_spec = node.metadata.get("multiscales")
    if multiscales_spec is None:
        raise ValueError(f"No multiscales metadata found in {store}")
    
    # Get the multiscales data
    multiscales = None
    for spec in node.specs:
        if isinstance(spec, Multiscales):
            multiscales = spec
            break
    
    if multiscales is None:
        raise ValueError(f"No multiscales spec found in {store}")
    
    # Get transformations from NGFF metadata
    transformations = _get_transformations_from_ngff_dict(node.metadata, fmt)
    
    # Check if this is single scale or multiscale
    datasets = multiscales_spec[0]["datasets"]
    
    if len(datasets) == 1:
        # Single scale - return DataArray
        dataset = datasets[0]
        path = dataset["path"]
        
        # Load the data
        data_array = node.data[0]  # First (and only) scale
        
        # Get coordinate system info
        axes = [axis["name"] for axis in multiscales_spec[0]["axes"]]
        
        # Create coordinates
        coords = compute_coordinates(data_array, axes, transformations)
        
        # Create DataArray
        xdata = DataArray(
            data=data_array,
            dims=axes,
            coords=coords
        )
        
        # Set transformations
        _set_transformations(xdata, transformations)
        
        return xdata
    
    else:
        # Multiscale - return DataTree
        dt = DataTree()
        
        for i, dataset in enumerate(datasets):
            scale_name = f"scale{i}"
            path = dataset["path"]
            
            # Load data for this scale
            data_array = node.data[i]
            
            # Get axes info
            axes = [axis["name"] for axis in multiscales_spec[0]["axes"]]
            
            # For multiscale, we need to compute coordinates for each scale
            # The transformations should be adjusted for each scale
            scale_transformations = transformations
            if i > 0:
                # For higher scales, we need to adjust transformations based on downsampling
                # This is handled by the coordinate computation
                pass
            
            coords = compute_coordinates(data_array, axes, scale_transformations)
            
            # Create DataArray for this scale
            scale_data = DataArray(
                data=data_array,
                dims=axes,
                coords=coords
            )
            
            # Set transformations
            _set_transformations(scale_data, scale_transformations)
            
            # Add to DataTree
            dt[scale_name] = scale_data
        
        return dt


def _write_raster(
    raster_type: Literal["image", "labels"],
    raster_data: Union[DataArray, DataTree],
    group: zarr.Group,
    name: str,
    fmt: Format = CurrentRasterFormat(),
    storage_options: Optional[Union[JSONDict, list[JSONDict]]] = None,
    label_metadata: Optional[JSONDict] = None,
    **metadata: Union[str, JSONDict, list[JSONDict]],
) -> None:
    assert raster_type in ["image", "labels"]
    # the argument "name" and "label_metadata" are only used for labels (to be precise, name is used in
    # write_multiscale_ngff() when writing metadata, but name is not used in write_image_ngff(). Maybe this is bug of
    # ome-zarr-py. In any case, we don't need that metadata and we use the argument name so that when we write labels
    # the correct group is created by the ome-zarr-py APIs. For images we do it manually in the function
    # _get_group_for_writing_data()
    if raster_type == "image":
        assert label_metadata is None
    else:
        metadata["name"] = name
        metadata["label_metadata"] = label_metadata

    write_single_scale_ngff = write_image_ngff if raster_type == "image" else write_labels_ngff
    write_multi_scale_ngff = write_multiscale_ngff if raster_type == "image" else write_multiscale_labels_ngff

    group_data = group.require_group(name) if raster_type == "image" else group

    def _get_group_for_writing_transformations() -> zarr.Group:
        if raster_type == "image":
            return group.require_group(name)
        return group["labels"][name]

    # convert channel names to channel metadata in omero
    if raster_type == "image":
        metadata["metadata"] = {"omero": {"channels": []}}
        channels = get_channels(raster_data)
        for c in channels:
            metadata["metadata"]["omero"]["channels"].append({"label": c})  # type: ignore[union-attr, index, call-overload]

    if isinstance(raster_data, DataArray):
        data = raster_data.data
        transformations = _get_transformations(raster_data)
        input_axes: tuple[str, ...] = tuple(raster_data.dims)
        chunks = raster_data.chunks
        parsed_axes = _get_valid_axes(axes=list(input_axes), fmt=fmt)
        if storage_options is not None:
            if "chunks" not in storage_options and isinstance(storage_options, dict):
                storage_options["chunks"] = chunks
        else:
            storage_options = {"chunks": chunks}
        # Scaler needs to be None since we are passing the data already downscaled for the multiscale case.
        # We need this because the argument of write_image_ngff is called image while the argument of
        # write_labels_ngff is called label.
        metadata[raster_type] = data
        write_single_scale_ngff(
            group=group_data,
            scaler=None,
            fmt=fmt,
            axes=parsed_axes,
            coordinate_transformations=None,
            storage_options=storage_options,
            **metadata,
        )
        assert transformations is not None
        overwrite_coordinate_transformations_raster(
            group=_get_group_for_writing_transformations(), transformations=transformations, axes=input_axes
        )
    elif isinstance(raster_data, DataTree):
        data = _iter_multiscale(raster_data, "data")
        list_of_input_axes: list[Any] = _iter_multiscale(raster_data, "dims")
        assert len(set(list_of_input_axes)) == 1
        input_axes = list_of_input_axes[0]
        # saving only the transformations of the first scale
        d = dict(raster_data["scale0"])
        assert len(d) == 1
        xdata = d.values().__iter__().__next__()
        transformations = _get_transformations_xarray(xdata)
        assert transformations is not None
        assert len(transformations) > 0
        chunks = _iter_multiscale(raster_data, "chunks")
        # coords = _iter_multiscale(raster_data, "coords")
        parsed_axes = _get_valid_axes(axes=list(input_axes), fmt=fmt)
        storage_options = [{"chunks": chunk} for chunk in chunks]
        write_multi_scale_ngff(
            pyramid=data,
            group=group_data,
            fmt=fmt,
            axes=parsed_axes,
            coordinate_transformations=None,
            storage_options=storage_options,
            **metadata,
        )
        assert transformations is not None
        overwrite_coordinate_transformations_raster(
            group=_get_group_for_writing_transformations(), transformations=transformations, axes=tuple(input_axes)
        )
    else:
        raise ValueError("Not a valid labels object")


def write_image(
    image: Union[DataArray, DataTree],
    group: zarr.Group,
    name: str,
    fmt: Format = CurrentRasterFormat(),
    storage_options: Optional[Union[JSONDict, list[JSONDict]]] = None,
    **metadata: Union[str, JSONDict, list[JSONDict]],
) -> None:
    _write_raster(
        raster_type="image",
        raster_data=image,
        group=group,
        name=name,
        fmt=fmt,
        storage_options=storage_options,
        **metadata,
    )


def write_labels(
    labels: Union[DataArray, DataTree],
    group: zarr.Group,
    name: str,
    fmt: Format = CurrentRasterFormat(),
    storage_options: Optional[Union[JSONDict, list[JSONDict]]] = None,
    label_metadata: Optional[JSONDict] = None,
    **metadata: JSONDict,
) -> None:
    _write_raster(
        raster_type="labels",
        raster_data=labels,
        group=group,
        name=name,
        fmt=fmt,
        storage_options=storage_options,
        label_metadata=label_metadata,
        **metadata,
    )
