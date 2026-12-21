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
