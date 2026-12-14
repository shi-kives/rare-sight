import React, { useState, useEffect } from 'react';
import { useAuth } from '../context/AuthContext.jsx';
import { listClassesApi } from '../api/addClass.js';
import styles from './SupportedClasses.module.css';

const SupportedClasses = ({ newAddedClass }) => {
  const { user } = useAuth();
  const [classes, setClasses] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    listClassesApi()
      .then((items) => { if (active) setClasses(items.map((item) => item.name).sort()); })
      .catch((error) => { if (import.meta.env.DEV) console.error('Could not load registered classes:', error); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [newAddedClass]);

  const isDiagnosticCentre = user?.role === 'Diagnostic Centre';

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <h3 className={styles.title}>Supported Disease Classes</h3>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
          {classes.length > 0 ? `${classes.length} registered` : ''}
        </span>
      </div>

      {classes.length > 0 ? (
        <div className={styles.badgeList}>
          {classes.map((cls) => (
            <span key={cls} className={styles.pill}>
              {cls}
            </span>
          ))}
        </div>
      ) : (
        <p className={styles.emptyNote}>
          {loading ? 'Loading registered classes...' : 'Could not load registered classes. Check the API connection.'}
        </p>
      )}

      {isDiagnosticCentre && (
        <div className={styles.diagnosticNotice}>
          <strong>Diagnostic Centre notice:</strong> Batch upload for multiple patients is planned for a future release.
        </div>
      )}
    </div>
  );
};

export default SupportedClasses;
