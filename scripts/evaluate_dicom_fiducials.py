"""Exercise DICOM spatial POINTs using only a generated oblique CT slice and landmarks."""

import argparse
import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import gdcm
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, SpatialFiducialsStorage, UID, generate_uid


# CT row, column and independently specified physical RAS coordinates in millimetres.
LANDMARKS = {
    "R1": (1, 1, (11.12, 4.84, 5.1)),
    "L1": (5, 15, (-8.4, -15.8, 8.7)),
    "R2": (18, 4, (18.56, -15.08, 20.4)),
    "L2": (10, 20, (-12.8, -26.6, 13.2)),
}
TOLERANCE_MM = 0.01


def item(**attributes):
    record = Dataset()
    for key, value in attributes.items():
        setattr(record, key, value)
    return record


def instance(path, sop_class, modality, study_uid):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, generate_uid()
    ds.PatientID = "BL-PHANTOM"
    ds.PatientName = "SYNTHETIC"
    ds.PatientSex = ds.PatientBirthDate = ds.ReferringPhysicianName = ds.AccessionNumber = ""
    ds.StudyDate = ds.ContentDate = "20000101"
    ds.StudyTime = ds.ContentTime = "120000"
    ds.StudyID, ds.InstanceNumber = "PHANTOM", 1
    ds.Modality, ds.Manufacturer = modality, "BrainLens engineering fixture"
    return ds


def make_source(path):
    ct = instance(path, CTImageStorage, "CT", generate_uid())
    ct.SeriesNumber = 1
    ct.FrameOfReferenceUID = generate_uid()
    ct.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ct.Rows = ct.Columns = 32
    ct.PixelSpacing = [1.5, 2]
    ct.ImageOrientationPatient = [0.8, 0.6, 0, -0.48, 0.64, 0.6]
    ct.ImagePositionPatient = [-12, -7, 4.2]
    ct.SliceThickness = 1
    ct.PositionReferenceIndicator = ct.PatientPosition = ct.KVP = ""
    ct.AcquisitionNumber = 1
    ct.SamplesPerPixel, ct.PhotometricInterpretation = 1, "MONOCHROME2"
    ct.BitsAllocated = ct.BitsStored = 16
    ct.HighBit, ct.PixelRepresentation = 15, 0
    ct.RescaleIntercept, ct.RescaleSlope = 0, 1
    pixels = bytearray(2 * ct.Rows * ct.Columns)
    for value, (row, column, _) in enumerate(LANDMARKS.values(), start=100):
        struct.pack_into("<H", pixels, 2 * (row * ct.Columns + column), value)
    ct.PixelData = bytes(pixels)
    ct.save_as(path, enforce_file_format=True)
    return ct.FrameOfReferenceUID


def write_fiducials(path, source_path, contact_frame_uid, *, template):
    if template is not False:
        raise ValueError("Patient-space export requires explicitly non-template contact coordinates")
    ct = pydicom.dcmread(source_path, stop_before_pixels=True)
    for name in ("FrameOfReferenceUID", "StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID", "SOPInstanceUID"):
        value = getattr(ct, name, "")
        if not value or not UID(value).is_valid:
            raise ValueError(f"Missing or invalid source {name}")
    if contact_frame_uid != ct.FrameOfReferenceUID:
        raise ValueError("Contact Frame of Reference UID differs from the source image")
    fid = instance(path, SpatialFiducialsStorage, "FID", ct.StudyInstanceUID)
    fid.SeriesNumber = 2
    fid.ContentLabel = "CONTACTS"
    fid.ContentDescription, fid.ContentCreatorName = "Synthetic CT contact markers", ""
    reference = item(ReferencedSOPClassUID=ct.SOPClassUID, ReferencedSOPInstanceUID=ct.SOPInstanceUID)
    fid.ReferencedSeriesSequence = [
        item(SeriesInstanceUID=ct.SeriesInstanceUID, ReferencedInstanceSequence=[reference])
    ]
    points = []
    for name, (_, _, (right, anterior, superior)) in LANDMARKS.items():
        points.append(item(FiducialIdentifier=name, ShapeType="POINT", NumberOfContourPoints=1,
                           ContourData=[-right, -anterior, superior]))
    fid.FiducialSetSequence = [item(FrameOfReferenceUID=ct.FrameOfReferenceUID,
                                    ReferencedImageSequence=[reference], FiducialSequence=points)]
    fid.save_as(path, enforce_file_format=True)


def reader(path):
    handle = gdcm.Reader()
    handle.SetFileName(str(path))
    if not handle.Read():
        raise ValueError(f"GDCM could not open {path.name}")
    return handle


def element(ds, group, number):
    tag = gdcm.Tag(group, number)
    if not ds.FindDataElement(tag):
        raise ValueError(f"Missing DICOM tag ({group:04x},{number:04x})")
    return ds.GetDataElement(tag)


def text_value(ds, group, number):
    return element(ds, group, number).GetByteValue().GetBuffer().rstrip(" \0")


def sequence(ds, group, number):
    seq = element(ds, group, number).GetValueAsSQ()
    return [seq.GetItem(i).GetNestedDataSet() for i in range(1, seq.GetNumberOfItems() + 1)]


def identity(ds, reference=False):
    return (text_value(ds, 0x0008, 0x1150 if reference else 0x0016),
            text_value(ds, 0x0008, 0x1155 if reference else 0x0018))


def decimals(ds, group, number):
    return [float(value) for value in text_value(ds, group, number).split("\\")]


def verify(ct_path, fid_path):
    ct_reader, fid_reader = reader(ct_path), reader(fid_path)
    ct, fid = ct_reader.GetFile().GetDataSet(), fid_reader.GetFile().GetDataSet()
    [group] = sequence(fid, 0x0070, 0x031C)
    [image] = sequence(group, 0x0008, 0x1140)
    [series] = sequence(fid, 0x0008, 0x1115)
    [instance_ref] = sequence(series, 0x0008, 0x114A)
    if not (identity(fid)[0] == str(SpatialFiducialsStorage) and identity(ct)[0] == str(CTImageStorage)
            and text_value(fid, 0x0008, 0x0060) == "FID"
            and identity(fid)[1] != identity(ct)[1]
            and identity(image, True) == identity(instance_ref, True) == identity(ct)
            and text_value(group, 0x0020, 0x0052) == text_value(ct, 0x0020, 0x0052)
            and text_value(fid, 0x0020, 0x000D) == text_value(ct, 0x0020, 0x000D)
            and text_value(series, 0x0020, 0x000E) == text_value(ct, 0x0020, 0x000E)
            and text_value(fid, 0x0020, 0x000E) != text_value(ct, 0x0020, 0x000E)):
        raise ValueError("Independent reader found a source identity mismatch")
    origin, direction = decimals(ct, 0x0020, 0x0032), decimals(ct, 0x0020, 0x0037)
    spacing = decimals(ct, 0x0028, 0x0030)
    pixels = element(ct, 0x7FE0, 0x0010).GetByteValue().GetBuffer().encode("utf8", errors="surrogateescape")
    columns_value = element(ct, 0x0028, 0x0011).GetByteValue().GetBuffer()
    columns, = struct.unpack("<H", columns_value.encode("utf8", errors="surrogateescape"))
    points = sequence(group, 0x0070, 0x031E)
    if len(points) != len(LANDMARKS):
        raise ValueError("Unexpected point count")
    errors = {}
    for point in points:
        name = text_value(point, 0x0070, 0x0310)
        if name in errors or name not in LANDMARKS or text_value(point, 0x0070, 0x0306) != "POINT":
            raise ValueError("Unexpected or duplicate point")
        if text_value(point, 0x3006, 0x0046) != "1":
            raise ValueError("Each fiducial must contain exactly one contour point")
        row, column, _ = LANDMARKS[name]
        if struct.unpack_from("<H", pixels, 2 * (row * columns + column))[0] != 100 + list(LANDMARKS).index(name):
            raise ValueError("The reference CT marker is missing")
        expected_lps = [origin[i] + column * spacing[1] * direction[i]
                        + row * spacing[0] * direction[i + 3] for i in range(3)]
        errors[name] = math.dist(decimals(point, 0x3006, 0x0050), expected_lps)
    return errors


def evaluate(directory):
    ct_path, fid_path = directory / "synthetic-ct.dcm", directory / "contacts.dcm"
    frame_uid = make_source(ct_path)
    write_fiducials(fid_path, ct_path, frame_uid, template=False)
    errors = verify(ct_path, fid_path)
    incomplete = pydicom.dcmread(ct_path)
    del incomplete.FrameOfReferenceUID
    missing = directory / "invalid-missing-frame.dcm"
    incomplete.save_as(missing, enforce_file_format=True)
    refused = []
    invalid_output = directory / "should-not-exist.dcm"
    for condition, source, frame, template in (
        ("missing-source-frame", missing, frame_uid, False),
        ("different-contact-frame", ct_path, generate_uid(), False),
        ("frame-name-only", ct_path, "subject-T1", False),
        ("template-with-matching-uid", ct_path, frame_uid, True),
    ):
        try:
            write_fiducials(invalid_output, source, frame, template=template)
        except ValueError as exc:
            refused.append({"input": condition, "reason": str(exc)})
    if len(refused) != 4 or invalid_output.exists():
        raise ValueError("A source identity rejection case failed")
    failures = sum(error > TOLERANCE_MM for error in errors.values())
    print(json.dumps({"points": len(errors), "error_mm": errors, "maximum_mm": max(errors.values()),
                      "tolerance_mm": TOLERANCE_MM, "failures": failures, "rejected": refused,
                      "writer": f"pydicom {pydicom.__version__}", "reader": f"GDCM {gdcm.Version.GetVersion()}"},
                     indent=2))
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory in which to retain the fixture")
    output = parser.parse_args().output_dir
    if output:
        output.mkdir(parents=True, exist_ok=False)
        raise SystemExit(evaluate(output))
    with TemporaryDirectory() as tmp:
        raise SystemExit(evaluate(Path(tmp)))
