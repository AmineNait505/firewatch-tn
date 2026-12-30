/** File input styled as a button, usable with the keyboard. */
export default function FilePicker({ onFile, className, children }) {
  return (
    <label className={`inline-block focus-within:outline-2 focus-within:outline-smoke ${className}`}>
      {children}
      <input
        type="file"
        accept="image/*"
        className="sr-only"
        onChange={(event) => {
          const file = event.target.files[0];
          event.target.value = ""; // allows choosing the same file again
          if (file) onFile(file);
        }}
      />
    </label>
  );
}
