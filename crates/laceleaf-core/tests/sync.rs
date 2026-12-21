#![cfg(unix)]
use std::os::unix::fs::symlink;

use laceleaf_core::Bucket;
use serde_json::{json, Value};

fn sync(b: &Bucket, dir: &std::path::Path) -> Value {
    b.call(&json!({"op": "sync_folder", "folder": dir.to_string_lossy()}).to_string(), None).unwrap()
}

fn listed(v: &Value, key: &str, field: &str) -> Vec<String> {
    v[key].as_array().unwrap().iter().map(|c| c[field].as_str().unwrap().to_string()).collect()
}

#[test]
fn symlinked_files_and_folders_are_synced_and_bad_links_are_reported() {
    let d = tempfile::tempdir().unwrap();
    let (media, src, bucket) = (d.path().join("media"), d.path().join("elsewhere"), d.path().join("bucket"));
    std::fs::create_dir_all(src.join("more")).unwrap();
    std::fs::create_dir_all(&media).unwrap();
    std::fs::write(src.join("a.mp4"), b"aaa").unwrap();
    std::fs::write(src.join("more/b.mp4"), b"bbb").unwrap();
    std::fs::write(media.join("plain.txt"), b"ppp").unwrap();
    symlink(src.join("a.mp4"), media.join("a.mp4")).unwrap();
    symlink(src.join("more"), media.join("more")).unwrap();
    symlink(src.join("missing.mp4"), media.join("dangling.mp4")).unwrap();
    symlink(&media, media.join("loop")).unwrap();

    let b = Bucket::open(&bucket).unwrap();
    let r = sync(&b, &media);
    assert_eq!(listed(&r, "changes", "path"), ["a.mp4", "more/b.mp4", "plain.txt"]);
    assert_eq!(listed(&r, "changes", "change"), ["added", "added", "added"]);
    assert_eq!(listed(&r, "skipped", "path"), ["dangling.mp4", "loop"]);
    assert!(r["skipped"][0]["reason"].as_str().unwrap().starts_with("broken symlink"));
    let files: Vec<String> = listed(&r, "changes", "unit_ref");
    assert!(files.iter().all(|u| u.starts_with("files:")));
}

#[test]
fn changes_list_updated_and_removed_files_with_their_unit_refs() {
    let d = tempfile::tempdir().unwrap();
    let media = d.path().join("media");
    std::fs::create_dir_all(&media).unwrap();
    std::fs::write(media.join("keep.txt"), b"1").unwrap();
    std::fs::write(media.join("edit.txt"), b"1").unwrap();
    std::fs::write(media.join("drop.txt"), b"1").unwrap();
    let b = Bucket::open(d.path().join("bucket")).unwrap();
    let first = sync(&b, &media);
    let old_drop = first["changes"].as_array().unwrap().iter().find(|c| c["path"] == "drop.txt").unwrap().clone();

    std::fs::write(media.join("edit.txt"), b"2").unwrap();
    std::fs::remove_file(media.join("drop.txt")).unwrap();
    let second = sync(&b, &media);
    assert_eq!(listed(&second, "changes", "path"), ["drop.txt", "edit.txt"]);
    assert_eq!(listed(&second, "changes", "change"), ["removed", "updated"]);
    assert_eq!(second["changes"][0]["unit_ref"], old_drop["unit_ref"]);
    assert_eq!(second["unchanged"], 1);
    assert!(sync(&b, &media)["changes"].as_array().unwrap().is_empty());
}

#[test]
fn a_symlink_alias_never_takes_paths_from_the_real_folder() {
    let d = tempfile::tempdir().unwrap();
    let media = d.path().join("media");
    std::fs::create_dir_all(media.join("videos/nested")).unwrap();
    std::fs::write(media.join("videos/clip.mp4"), b"clip").unwrap();
    std::fs::write(media.join("videos/nested/deep.mp4"), b"deep").unwrap();
    let b = Bucket::open(d.path().join("bucket")).unwrap();
    let first = sync(&b, &media);
    // `alias` sorts before `videos`, and `zlink/inner` links into the real tree from inside another link.
    symlink(media.join("videos"), media.join("alias")).unwrap();
    std::fs::create_dir_all(d.path().join("outside")).unwrap();
    symlink(media.join("videos/nested"), d.path().join("outside/inner")).unwrap();
    symlink(d.path().join("outside"), media.join("zlink")).unwrap();

    let second = sync(&b, &media);
    assert!(second["changes"].as_array().unwrap().is_empty(), "{second}");
    assert_eq!(second["rev"], first["rev"]);
    assert_eq!(second["unchanged"], 2);
    assert_eq!(listed(&second, "skipped", "path"), ["alias", "zlink/inner"]);
}

#[test]
fn a_file_larger_than_one_copy_chunk_keeps_its_exact_bytes_and_hash() {
    use sha2::{Digest, Sha256};
    let d = tempfile::tempdir().unwrap();
    let (media, bucket) = (d.path().join("media"), d.path().join("bucket"));
    std::fs::create_dir_all(&media).unwrap();
    let bytes: Vec<u8> = (0..(3 << 20) + 12_345u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    std::fs::write(media.join("clip.mp4"), &bytes).unwrap();
    let want = hex::encode(Sha256::digest(&bytes));

    let b = Bucket::open(&bucket).unwrap();
    let r = sync(&b, &media);
    assert_eq!(listed(&r, "changes", "sha256"), [want.clone()]);
    let blob = std::fs::read(bucket.join("blobs").join(&want[..2]).join(&want)).unwrap();
    assert!(blob == bytes, "blob bytes differ from the source file");
    let stray: Vec<_> = walk(&bucket.join("blobs")).into_iter().filter(|p| p.ends_with(".tmp")).collect();
    assert!(stray.is_empty(), "temp files left behind: {stray:?}");
    assert_eq!(sync(&b, &media)["unchanged"], 1);
}

fn walk(dir: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() { out.extend(walk(&p)); } else { out.push(p.to_string_lossy().into_owned()); }
    }
    out
}

#[test]
fn a_failed_sync_leaves_no_staged_copies_behind() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    let (media, bucket) = (d.path().join("media"), d.path().join("bucket"));
    std::fs::create_dir_all(&media).unwrap();
    std::fs::write(media.join("a.mp4"), vec![7u8; (1 << 20) + 1]).unwrap();
    std::fs::write(media.join("z.mp4"), b"zzz").unwrap();
    std::fs::set_permissions(media.join("z.mp4"), std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(media.join("z.mp4")).is_ok() {
        return; // running as root: permissions don't block reads
    }

    let b = Bucket::open(&bucket).unwrap();
    let err = b.call(&json!({"op": "sync_folder", "folder": media.to_string_lossy()}).to_string(), None);
    assert!(err.is_err(), "sync should fail on the unreadable file");
    let blobs = bucket.join("blobs");
    let left = if blobs.exists() { walk(&blobs) } else { Vec::new() };
    assert!(left.is_empty(), "files left in blobs/ after a failed sync: {left:?}");

    std::fs::set_permissions(media.join("z.mp4"), std::fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(listed(&sync(&b, &media), "changes", "path"), ["a.mp4", "z.mp4"]);
    assert!(walk(&blobs).iter().all(|p| !p.ends_with(".tmp")));
}
