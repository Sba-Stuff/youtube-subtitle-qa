import os

def main():
    input_file = input("Enter the path to your HTML txt file: ").strip()

    if not os.path.isfile(input_file):
        print(f"File '{input_file}' not found!")
        return

    video_links = set()

    # Try multiple encodings
    encodings_to_try = ["utf-8", "windows-1252", "latin1"]

    for enc in encodings_to_try:
        try:
            with open(input_file, "r", encoding=enc, errors="ignore") as f:
                for line in f:
                    parts = line.split('"')
                    for part in parts:
                        if "/watch?v=" in part:
                            clean_link = part.replace("&amp;", "&")
                            video_links.add(clean_link)
            break  # success, stop trying encodings
        except Exception as e:
            print(f"Failed with encoding {enc}: {e}")
            continue

    if video_links:
        output_file = "extracted_links_"+input_file
        try:
            with open(output_file, "w", encoding="utf-8") as f_out:
                for link in sorted(video_links):
                    f_out.write(link + "\n")  # <-- no https://www.youtube.com prefix
            print(f"{len(video_links)} unique video links extracted and saved to '{output_file}'.")
        except Exception as e:
            print(f"Error writing to file: {e}")
    else:
        print("No YouTube video links found in the file.")

if __name__ == "__main__":
    main()